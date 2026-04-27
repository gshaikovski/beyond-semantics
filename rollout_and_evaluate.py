"""
Rollout + evaluate against a running vLLM server.

Reads a JSONL test set, sends completion requests to vLLM (optionally distributed
across multiple GPU instances on consecutive ports), and writes per-prompt
greedy/sampling JSONL results plus an aggregate accuracies JSON.

Trace correctness is checked by replaying the model's reasoning against the
domain's symbolic verifier (qkv_eval_without_f for maze, sokoban_eval for sokoban).
"""
import argparse
import asyncio
import json
import os
import random
import time
from pathlib import Path

import aiohttp

from src.qkv_eval_without_f import evaluate_trace_response as etr_maze
from src.sokoban_eval import evaluate_trace_response as etr_sokoban

VLLM_COMPLETIONS_API_URL_TEMPLATE = "http://localhost:{port}/v1/completions"
VLLM_MODELS_API_URL_TEMPLATE = "http://localhost:{port}/v1/models"


def evaluate_trace_response(response, prompt, domain_name, grid_size):
    if domain_name == "maze":
        return etr_maze(response, prompt, maze_size=grid_size)
    elif domain_name == "sokoban":
        return etr_sokoban(response, prompt, grid_size=grid_size)
    raise NotImplementedError(f"Domain {domain_name} not implemented")

# --- Helper Functions ---

def load_test_dataset(file_path: str) -> list[dict]:
    """Loads the test dataset from a JSONL file."""
    if not Path(file_path).exists():
        raise FileNotFoundError(f"Data file not found: {file_path}")
    dataset = []
    with open(file_path, "r") as f:
        for line in f:
            if line.strip():
                dataset.append(json.loads(line))
    print(f"Loaded {len(dataset)} items from {file_path}")
    return dataset

def format_data_item(dataset_item: dict, item_index: int, no_pre_process: bool = False, solution_only: bool = False) -> dict:
    """Formats a single dataset item for LLM processing and evaluation."""
    original_prompt_text = dataset_item["text"] # This is the raw "start 1 0 goal..." string
    
    # Logic from original format_data, adapted
    prompt_parts = original_prompt_text.split("reasoning")
    llm_input_prompt_base = "<|bos|> " + prompt_parts[0].strip()
    spec = llm_input_prompt_base.replace("<|bos|>", "").replace(" query ", "").strip()
    
    # solution_only = True # As per original script's default
    if not solution_only:
        llm_input_prompt = llm_input_prompt_base + " reasoning"
    else:
        llm_input_prompt = llm_input_prompt_base + " solution"
    
    if no_pre_process:
        llm_input_prompt =  "<|bos|> " + original_prompt_text
    
    return {
        "original_prompt_text": original_prompt_text, # For evaluate_trace_response
        "llm_input_prompt": llm_input_prompt,       # For vLLM
        "spec": spec,
        "solution_only": solution_only,
        "line_index": item_index
    }

def create_payloads_for_item(
    formatted_item: dict, 
    model_name: str, 
    max_position_embeddings: int, 
    sampling_temp: float, 
    num_samples_for_sampling: int
) -> list[dict]:
    """Creates greedy and sampling payloads for a single formatted item."""
    payloads = []
    
    base_metadata = {
        "original_prompt_text": formatted_item["original_prompt_text"],
        "llm_input_prompt": formatted_item["llm_input_prompt"],
        "spec": formatted_item["spec"],
        "line_index": formatted_item["line_index"],
        "solution_only": formatted_item["solution_only"],
    }

    max_tokens = max_position_embeddings - formatted_item["llm_input_prompt"].count(" ") - 1

    if sampling_temp > 0 and num_samples_for_sampling > 0:
        for s_iter in range(num_samples_for_sampling): # Iterate to get sample_iteration_num
            sampling_vllm_payload = {
                "model": model_name,
                "prompt": formatted_item["llm_input_prompt"],
                "max_tokens": max_tokens,
                "temperature": sampling_temp,
                "stop": ["eos"] # Added a common stop token
            }
            current_sample_metadata = {**base_metadata, "type": "sampling", "sample_iteration_num": s_iter}
            payloads.append({
                "vllm_payload": sampling_vllm_payload,
                "metadata": current_sample_metadata
            })
    elif num_samples_for_sampling == 1 and sampling_temp > 0:
        sampling_vllm_payload = {
            "model": model_name,
            "prompt": formatted_item["llm_input_prompt"],
            "max_tokens": max_tokens,
            "temperature": sampling_temp,
            "stop": ["eos"] # Added a common stop token
        }
        current_sample_metadata = {**base_metadata, "type": "sampling", "sample_iteration_num": 0}
        payloads.append({
            "vllm_payload": sampling_vllm_payload,
            "metadata": current_sample_metadata
        })
    else:
        greedy_vllm_payload = {
        "model": model_name,
        "prompt": formatted_item["llm_input_prompt"],
        "max_tokens": max_tokens,
        "temperature": 0.0, # Greedy
        "stop": ["eos"] # Added a common stop token
    }
        payloads.append({
            "vllm_payload": greedy_vllm_payload,
            "metadata": {**base_metadata, "type": "greedy"}
        })
    
    return payloads

async def fetch_vllm_model_name(session: aiohttp.ClientSession, models_url: str) -> str | None:
    """Fetches the first available model name from the vLLM server."""
    print(f"Attempting to fetch model name from {models_url}...")
    try:
        async with session.get(models_url) as response:
            if response.status == 200:
                data = await response.json()
                if data.get("data") and len(data["data"]) > 0:
                    model_id = data["data"][0].get("id")
                    if model_id:
                        print(f"Successfully fetched model name: {model_id}")
                        return model_id
                print("Error: No model data found or 'id' missing.")
                return None
            else:
                print(f"Error fetching model name: HTTP {response.status}, {await response.text()}")
                return None
    except aiohttp.ClientConnectorError as e:
        print(f"Connection Error while fetching model name: {e}")
        return None
    except Exception as e:
        print(f"Failed to fetch model name: {e}")
        return None

async def send_vllm_request(
    session: aiohttp.ClientSession, 
    completions_url: str, 
    request_object: dict
) -> tuple[str | None, int, dict]:
    """Sends a request to vLLM and returns response text, status, and metadata."""
    payload = request_object["vllm_payload"]
    metadata = request_object["metadata"]
    request_id = f"idx_{metadata['line_index']}_{metadata['type']}" # Simple request identifier
    
    # print(f"Sending request {request_id} for model {payload.get('model')}...")
    try:
        start_time = time.monotonic()
        async with session.post(completions_url, json=payload, timeout=None) as response:
            response_text = await response.text() # Get raw text first
            end_time = time.monotonic()
            # Always print request diagnostics
            if metadata['type'] == "greedy":
                print(f"Request {request_id}: Status {response.status}, Time: {end_time - start_time:.2f}s, Prompt (first 30 chars): '{payload['prompt'][:30]}...' ")
            
            if response.status == 200:
                try:
                    response_data = json.loads(response_text)
                    generated_text = response_data.get('choices', [{}])[0].get('text', '')
                    print(f"Request {request_id} successful. Generated text length: {len(generated_text)}")
                    return generated_text.strip(), response.status, metadata
                except json.JSONDecodeError:
                    print(f"Request {request_id}: JSONDecodeError. Response was: {response_text[:200]}")
                    return f"JSONDecodeError: {response_text}", response.status, metadata # Return error message as text
            else:
                print(f"Request {request_id}: Error Status {response.status}. Response: {response_text[:200]}")
                return response_text, response.status, metadata # Return error response text
                
    except aiohttp.ClientConnectorError as e:
        print(f"Request {request_id}: Connection Error - {e}")
        return f"Connection Error: {e}", -1, metadata # Use -1 for connection error status
    except Exception as e:
        print(f"Request {request_id}: Failed - {e}")
        return f"Exception: {e}", -2, metadata # Use -2 for other exceptions

# Helper function to process and save a single result entry
def process_and_save_single_result(llm_response_text, status, metadata, file_handle, no_eval: bool = False, no_pre_process: bool = False, solution_only: bool = False, domain_name: str = "maze", grid_size: tuple = (30, 30)):
    output_entry = {
        "original_prompt": metadata["original_prompt_text"],
        "prompt": metadata["llm_input_prompt"],
        "spec": metadata["spec"],
        "model_response": None, # Default
        "trace_is_valid": False,
        "llm_plan_is_valid": False,
        "errors": ["Request or evaluation failed"],
        "llm_plan_errors": [],
        "vllm_status": status,
        "line_index": metadata["line_index"]
    }
    # Add sample_iteration_num if present in metadata (for sampling requests)
    if "sample_iteration_num" in metadata:
        output_entry["sample_iteration_num"] = metadata["sample_iteration_num"]

    if status == 200 and llm_response_text:
        output_entry["model_response"] = llm_response_text
        # Conditionally perform evaluation
        if no_eval:
            output_entry.update({
                "trace_is_valid": None, # Indicate skipped evaluation
                "llm_plan_is_valid": None,
                "confusion_matrix": {},
                "errors": ["Evaluation skipped"],
                "llm_plan_errors": ["Evaluation skipped"]
            })
        else:
            
            if no_pre_process:
                intervention_reasoning_half = metadata["original_prompt_text"].split("reasoning")[1]
                llm_response_text = intervention_reasoning_half.strip() + " " + llm_response_text.strip()

            tokenized_llm_response = llm_response_text.split()
            tokenized_original_prompt = metadata["spec"].split()
            
            try:
                trace_valid, plan_valid, trace_errs, plan_errs = evaluate_trace_response(
                    tokenized_llm_response,
                    tokenized_original_prompt,
                    domain_name,
                    grid_size,
                )
                confusion_matrix_values = {
                    "both_valid": trace_valid and plan_valid,
                    "trace_valid_plan_invalid": trace_valid and not plan_valid,
                    "trace_invalid_plan_valid": not trace_valid and plan_valid,
                    "both_invalid": not trace_valid and not plan_valid
                }
                output_entry.update({
                    "trace_is_valid": trace_valid,
                    "llm_plan_is_valid": plan_valid,
                    "confusion_matrix": confusion_matrix_values,
                    "errors": trace_errs if trace_errs else ["No trace errors"],
                    "llm_plan_errors": plan_errs if plan_errs else ["No plan errors"]
                })
            except Exception as e:
                print(f"Error during evaluation for line {metadata['line_index']} ({metadata.get('type', 'unknown_type')} s_iter {metadata.get('sample_iteration_num', 'N/A')}): {e}")
                output_entry["errors"] = [f"Evaluation exception: {str(e)}"]
                output_entry["llm_plan_errors"] = [] # Keep plan errors empty on eval exception
    else:
        output_entry["model_response"] = llm_response_text 
        output_entry["errors"] = [f"vLLM request failed or produced no text. Status: {status}"]
        if llm_response_text and "JSONDecodeError" in llm_response_text :
                output_entry["errors"].append(llm_response_text)

    file_handle.write(json.dumps(output_entry) + "\n")

# --- Core Evaluation Logic ---
async def run_evaluation(
    data_file: str,
    max_position_embeddings: int = 4096,
    output_dir: str = "./outputs/rollouts",
    vllm_base_port: int = 8000,
    num_gpus: int = 1,
    vllm_model: str | None = None,
    sampling_temperature: float = 0.7,
    num_samples: int = 0,
    request_batch_size: int = 1000,
    no_eval: bool = False,
    no_pre_process: bool = False,
    solution_only: bool = False,
    domain_name: str = "maze",
    grid_size: tuple = (30, 30),
):
    """Runs the vLLM rollout and evaluation process."""

    vllm_models_url = VLLM_MODELS_API_URL_TEMPLATE.format(port=vllm_base_port)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"Distributing requests starting from base port: {vllm_base_port} across {num_gpus} GPU instances.")
    print(f"Output directory: {output_path.resolve()}")

    full_test_dataset = load_test_dataset(data_file)
    # Create a filename-safe string from the data_file path stem (filename without extension)
    cleaned_data_path_stem = Path(data_file).stem
    test_dataset = full_test_dataset[:] 
    print(f"Using full dataset with {len(test_dataset)} items.")

    all_payloads_to_process = [] 
    model_name_for_files = "unknown_model"

    connector = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=connector) as session:
        model_name = vllm_model
        if not model_name:
            model_name = os.environ.get("VLLM_MODEL")
        if not model_name:
            print("VLLM model name not provided. Attempting dynamic fetch...")
            model_name = await fetch_vllm_model_name(session, vllm_models_url)
        
        if not model_name:
            print("FATAL: Could not determine vLLM model name. Exiting.")
            return
        print(f"Using vLLM model: {model_name}")
        model_name_for_files = model_name.replace("/", "_").strip("_")

        # Append cleaned data path stem to filenames
        greedy_results_file_path = output_path / f"greedy_results_{model_name_for_files}_{cleaned_data_path_stem}.jsonl"
        sampling_results_file_path = output_path / f"sampling_results_{model_name_for_files}_{cleaned_data_path_stem}.jsonl"
        print(f"Greedy results will be saved to: {greedy_results_file_path}")
        print(f"Sampling results will be saved to: {sampling_results_file_path}")

        print(f"\n--- Generating all payloads for {len(test_dataset)} items... ---")
        for i, item_data in enumerate(test_dataset):
            formatted_item = format_data_item(item_data, i, no_pre_process, solution_only)
            item_payloads = create_payloads_for_item(
                formatted_item, model_name, max_position_embeddings, 
                sampling_temperature,
                num_samples 
            )
            all_payloads_to_process.extend(item_payloads)
        
        print(f"Generated a total of {len(all_payloads_to_process)} payloads (greedy and all samples).")
        
        # shuffle the payloads
        random.shuffle(all_payloads_to_process)
        
        print(f"Shuffled the payloads")

        with open(greedy_results_file_path, "w") as f_greedy, \
             open(sampling_results_file_path, "w") as f_sampling:

            num_total_payloads = len(all_payloads_to_process)
            num_batches = (num_total_payloads + request_batch_size - 1) // request_batch_size

            print(f"\n--- Processing {num_total_payloads} payloads in {num_batches} batches of size {request_batch_size} ---")
            overall_start_time = time.monotonic()

            if num_gpus <= 0:
                print("FATAL: --num-gpus must be a positive integer.")
                return

            for batch_num in range(num_batches):
                batch_start_index = batch_num * request_batch_size
                batch_end_index = min((batch_num + 1) * request_batch_size, num_total_payloads)
                current_batch_payloads = all_payloads_to_process[batch_start_index:batch_end_index]

                if not current_batch_payloads:
                    continue

                print(f"\n-- Sending Batch {batch_num + 1}/{num_batches} ({len(current_batch_payloads)} requests) -- Processing results as they arrive --")
                
                tasks = []
                for i, req_obj in enumerate(current_batch_payloads):
                    target_gpu_offset = i % num_gpus
                    target_port = vllm_base_port + target_gpu_offset
                    dynamic_completions_url = VLLM_COMPLETIONS_API_URL_TEMPLATE.format(port=target_port)
                    tasks.append(send_vllm_request(session, dynamic_completions_url, req_obj))
                
                num_processed_in_batch = 0
                batch_start_time = time.monotonic()
                for future in asyncio.as_completed(tasks):
                    try:
                        llm_response_text, status, metadata = await future
                        target_file_handle = f_greedy if metadata["type"] == "greedy" else f_sampling
                        # Process and save result immediately
                        process_and_save_single_result(
                            llm_response_text, status, metadata, target_file_handle,
                            no_eval=no_eval,
                            no_pre_process=no_pre_process,
                            solution_only=solution_only,
                            domain_name=domain_name,
                            grid_size=grid_size,
                        )
                        num_processed_in_batch += 1
                        # Optional: Add progress print here if desired, e.g.:
                        # print(f"Batch {batch_num + 1}: Processed {num_processed_in_batch}/{len(tasks)}", end="\r")
                    except Exception as e:
                        # Handle potential exceptions from await future or process_and_save
                        # We might not have metadata if the task failed early
                        print(f"\nError processing a result in batch {batch_num + 1}: {e}") 

                batch_end_time = time.monotonic()
                # Clear the optional progress line if it was used
                # print(" " * 80, end="\r") 
                print(f"-- Batch {batch_num + 1} processing complete ({num_processed_in_batch}/{len(tasks)} successful). Time: {batch_end_time - batch_start_time:.2f}s --")
            
            overall_end_time = time.monotonic()
            print(f"\n--- ALL BATCHES COMPLETE --- Total time for all batches: {overall_end_time - overall_start_time:.2f}s ---")

    # --- Final accuracy calculations and summary ---
    if no_eval:
        print("\n--- Evaluation skipped as per --no-eval flag. --- ")
        # Still return paths to the rollout files
        all_paths = {
            "greedy_results_file_path": greedy_results_file_path.resolve() if 'greedy_results_file_path' in locals() else None,
            "sampling_results_file_path": sampling_results_file_path.resolve() if 'sampling_results_file_path' in locals() else None,
            "accuracies_file_path": None
        }
        return all_paths

    print(f"\n--- Aggregated Results Summary & Accuracy Calculation ---")
    n = num_samples
    accuracies = {
        "greedy": {"llm_plan_accuracy": 0.0, "count": 0, "confusion_matrix": {"both_valid": 0, "trace_valid_plan_invalid": 0, "trace_invalid_plan_valid": 0, "both_invalid": 0, "ITVP": 0}, "trace_accuracy": 0.0},
        "sampling": {"llm_plan_accuracy": 0.0, "count": 0, "confusion_matrix": {"both_valid": 0, "trace_valid_plan_invalid": 0, "trace_invalid_plan_valid": 0, "both_invalid": 0, "ITVP": 0}, "trace_accuracy": 0.0},
        f"sampling_pass_at_{n}": {"llm_plan_accuracy": 0.0, "trace_accuracy": 0.0, "count": 0, "avg_unique_res_count": 0.0},
        f"sampling_avg_at_{n}": {"llm_plan_accuracy": 0.0, "count": 0, "confusion_matrix": {"both_valid": 0, "trace_valid_plan_invalid": 0, "trace_invalid_plan_valid": 0, "both_invalid": 0, "ITVP": 0}, "trace_accuracy": 0.0, }
    }

    final_greedy_output_entries = []
    final_sampling_output_entries = []

    if greedy_results_file_path.exists():
        with open(greedy_results_file_path, "r") as f:
            for line in f:
                final_greedy_output_entries.append(json.loads(line))
    
    if sampling_results_file_path.exists():
        with open(sampling_results_file_path, "r") as f:
            for line in f:
                final_sampling_output_entries.append(json.loads(line))

    if final_greedy_output_entries:
        greedy_llm_plan_correct = sum(1 for entry in final_greedy_output_entries if entry.get("llm_plan_is_valid", False))
        greedy_trace_correct = sum(1 for entry in final_greedy_output_entries if entry.get("trace_is_valid", False))
        accuracies["greedy"]["llm_plan_accuracy"] = greedy_llm_plan_correct / len(final_greedy_output_entries)
        accuracies["greedy"]["trace_accuracy"] = greedy_trace_correct / len(final_greedy_output_entries)
        accuracies["greedy"]["count"] = len(final_greedy_output_entries)
        accuracies["greedy"]["confusion_matrix"]["both_valid"] = sum(1 for entry in final_greedy_output_entries if entry.get("confusion_matrix", {}).get("both_valid", False))
        accuracies["greedy"]["confusion_matrix"]["trace_valid_plan_invalid"] = sum(1 for entry in final_greedy_output_entries if entry.get("confusion_matrix", {}).get("trace_valid_plan_invalid", False))
        accuracies["greedy"]["confusion_matrix"]["trace_invalid_plan_valid"] = sum(1 for entry in final_greedy_output_entries if entry.get("confusion_matrix", {}).get("trace_invalid_plan_valid", False))
        accuracies["greedy"]["confusion_matrix"]["both_invalid"] = sum(1 for entry in final_greedy_output_entries if entry.get("confusion_matrix", {}).get("both_invalid", False))
        if (accuracies["greedy"]["confusion_matrix"]["trace_invalid_plan_valid"] + accuracies["greedy"]["confusion_matrix"]["both_valid"]) > 0:
            accuracies["greedy"]["confusion_matrix"]["ITVP"] = accuracies["greedy"]["confusion_matrix"]["trace_invalid_plan_valid"] / (accuracies["greedy"]["confusion_matrix"]["trace_invalid_plan_valid"] + accuracies["greedy"]["confusion_matrix"]["both_valid"])
        else:
            accuracies["greedy"]["confusion_matrix"]["ITVP"] = 0.0


    if final_sampling_output_entries:
        sampling_llm_plan_correct = sum(1 for entry in final_sampling_output_entries if entry.get("llm_plan_is_valid", False))
        sampling_trace_correct = sum(1 for entry in final_sampling_output_entries if entry.get("trace_is_valid", False))
        accuracies[f"sampling_avg_at_{n}"]["llm_plan_accuracy"] = sampling_llm_plan_correct / len(final_sampling_output_entries)
        accuracies[f"sampling_avg_at_{n}"]["trace_accuracy"] = sampling_trace_correct / len(final_sampling_output_entries)
        accuracies[f"sampling_avg_at_{n}"]["count"] = len(final_sampling_output_entries)
        accuracies[f"sampling_avg_at_{n}"]["confusion_matrix"]["both_valid"] = sum(1 for entry in final_sampling_output_entries if entry.get("confusion_matrix", {}).get("both_valid", False))
        accuracies[f"sampling_avg_at_{n}"]["confusion_matrix"]["trace_valid_plan_invalid"] = sum(1 for entry in final_sampling_output_entries if entry.get("confusion_matrix", {}).get("trace_valid_plan_invalid", False))
        accuracies[f"sampling_avg_at_{n}"]["confusion_matrix"]["trace_invalid_plan_valid"] = sum(1 for entry in final_sampling_output_entries if entry.get("confusion_matrix", {}).get("trace_invalid_plan_valid", False))
        accuracies[f"sampling_avg_at_{n}"]["confusion_matrix"]["both_invalid"] = sum(1 for entry in final_sampling_output_entries if entry.get("confusion_matrix", {}).get("both_invalid", False))
        if (accuracies[f"sampling_avg_at_{n}"]["confusion_matrix"]["trace_invalid_plan_valid"] + accuracies[f"sampling_avg_at_{n}"]["confusion_matrix"]["both_valid"]) > 0:
            accuracies[f"sampling_avg_at_{n}"]["confusion_matrix"]["ITVP"] = accuracies[f"sampling_avg_at_{n}"]["confusion_matrix"]["trace_invalid_plan_valid"] / (accuracies[f"sampling_avg_at_{n}"]["confusion_matrix"]["trace_invalid_plan_valid"] + accuracies[f"sampling_avg_at_{n}"]["confusion_matrix"]["both_valid"])
        else:   
            accuracies[f"sampling_avg_at_{n}"]["confusion_matrix"]["ITVP"] = 0.0
            
        # Group by prompt
        from collections import defaultdict
        prompt_to_entries = defaultdict(list)
        for entry in final_sampling_output_entries:
            prompt_to_entries[entry["prompt"]].append(entry)
        total_prompts = len(prompt_to_entries)
        pass_llm_plan = 0
        pass_trace = 0
        #pass_confusion = {"both_valid": 0, "trace_valid_plan_invalid": 0, "trace_invalid_plan_valid": 0, "both_invalid": 0}
        unique_res_count = []
        num_prompts_with_invalid_trace_valid_plan_positive_advantage = 0
        num_prompts = 0
        for prompt, entries in prompt_to_entries.items():
            num_prompts += 1
            # pass@N: at least one sample is valid
            if any(e.get("llm_plan_is_valid", False) for e in entries):
                pass_llm_plan += 1
            if any(e.get("trace_is_valid", False) for e in entries):
                pass_trace += 1
            # For confusion matrix: if any sample is in that cell, count this prompt as that cell
            categories_present = set()
            for e in entries:
                for cat in ["both_valid", "trace_valid_plan_invalid", "trace_invalid_plan_valid", "both_invalid"]:
                    if e.get("confusion_matrix", {}).get(cat, False):
                        categories_present.add(cat)
                        break
            
            plan_valid = False
            plan_invalid = False
            for e in entries:
                if e.get("llm_plan_is_valid", False):
                    plan_valid = True
                else:
                    plan_invalid = True
                    
            if plan_valid and plan_invalid:
                for e in entries:
                    if e.get("llm_plan_is_valid", False):
                        if e.get("trace_is_valid", True):
                            num_prompts_with_invalid_trace_valid_plan_positive_advantage += 1
                            break

            unique_res_count.append(len(categories_present))
            
        avg_unique_res_count = sum(unique_res_count) / total_prompts if total_prompts else 0.0
        
        accuracies[f"sampling_pass_at_{n}"]["num_prompts"] = num_prompts
        accuracies[f"sampling_pass_at_{n}"]["llm_plan_accuracy"] = pass_llm_plan / total_prompts if total_prompts else 0.0
        accuracies[f"sampling_pass_at_{n}"]["trace_accuracy"] = pass_trace / total_prompts if total_prompts else 0.0
        accuracies[f"sampling_pass_at_{n}"]["count"] = total_prompts
        accuracies[f"sampling_pass_at_{n}"]["avg_unique_res_count"] = avg_unique_res_count
        accuracies[f"sampling_pass_at_{n}"]["num_prompts_with_invalid_trace_valid_plan_positive_advantage"] = num_prompts_with_invalid_trace_valid_plan_positive_advantage
        # ITVP for pass@N
        # denom = pass_confusion["trace_invalid_plan_valid"] + pass_confusion["both_valid"]
        # if denom > 0:
        #     accuracies["sampling_pass_at_n"]["confusion_matrix"]["ITVP"] = pass_confusion["trace_invalid_plan_valid"] / denom
        # else:
        #     accuracies["sampling_pass_at_n"]["confusion_matrix"]["ITVP"] = 0.0
        #print(f"\n--- Pass@N (per prompt) accuracy for sampling ---")
       
        #all_paths["sampling_pass_at_n_file_path"] = pass_at_n_file_path.resolve()

    # Append cleaned data path stem to filename
    accuracies_file_name = f"accuracies_{model_name_for_files}_{cleaned_data_path_stem}_samples_{n}.json"
    accuracies_file_path = output_path / accuracies_file_name

    with open(accuracies_file_path, "w") as f_acc:
        json.dump(accuracies, f_acc, indent=4)
    
    print(f"Accuracies saved to: {accuracies_file_path.resolve()}")
    
    print(f"Accuracy results: {json.dumps(accuracies, indent=4)}")
    
    all_paths = {
        "greedy_results_file_path": greedy_results_file_path.resolve(),
        "sampling_results_file_path": sampling_results_file_path.resolve(),
        "accuracies_file_path": accuracies_file_path.resolve(),
    }
    
    return all_paths

async def main():
    parser = argparse.ArgumentParser(description="Rollout and evaluate responses from a vLLM server.")
    parser.add_argument("--data-file", type=str, required=True,
                        help="Path to the input JSONL test dataset.")
    parser.add_argument("--output-dir", type=str,
                        default=os.environ.get("OUTPUT_DIR", "./outputs") + "/rollouts",
                        help="Directory to save result files (env: OUTPUT_DIR).")
    parser.add_argument("--vllm-base-port", type=int, default=8000,
                        help="Base port for the first vLLM GPU server instance (e.g., 8000 for GPU0).")
    parser.add_argument("--num-gpus", type=int, default=1,
                        help="Number of vLLM server instances on consecutive ports starting at --vllm-base-port.")
    parser.add_argument("--vllm-model", type=str, default=None,
                        help="vLLM model name; falls back to VLLM_MODEL env var or dynamic fetch from /v1/models.")
    parser.add_argument("--max-position-embeddings", type=int, default=4096,
                        help="Model context length; bounds max_tokens per request.")
    parser.add_argument("--sampling-temperature", type=float, default=0.7,
                        help="Sampling temperature (>0 enables sampling payloads).")
    parser.add_argument("--num-samples", type=int, default=0,
                        help="Sampling rollouts per prompt; 0 means greedy only.")
    parser.add_argument("--request-batch-size", type=int, default=1000,
                        help="Number of requests sent per client-side batch.")
    parser.add_argument("--domain", type=str, default="maze", choices=["maze", "sokoban"],
                        help="Domain for the symbolic verifier.")
    parser.add_argument("--grid-size", type=int, default=None,
                        help="Grid side length (default 30 for maze, 7 for sokoban).")
    parser.add_argument("--solution-only", action="store_true",
                        help="Prompt with 'solution' instead of 'reasoning' (skip the trace).")
    parser.add_argument("--no-pre-process", action="store_true",
                        help="Pass the raw text through without splitting on 'reasoning'.")
    parser.add_argument("--no-eval", action="store_true",
                        help="Skip evaluation; just collect rollouts.")
    args = parser.parse_args()

    side = args.grid_size if args.grid_size is not None else (30 if args.domain == "maze" else 7)
    grid_size = (side, side)

    await run_evaluation(
        data_file=args.data_file,
        max_position_embeddings=args.max_position_embeddings,
        output_dir=args.output_dir,
        vllm_base_port=args.vllm_base_port,
        num_gpus=args.num_gpus,
        vllm_model=args.vllm_model,
        sampling_temperature=args.sampling_temperature,
        num_samples=args.num_samples,
        request_batch_size=args.request_batch_size,
        no_eval=args.no_eval,
        no_pre_process=args.no_pre_process,
        solution_only=args.solution_only,
        domain_name=args.domain,
        grid_size=grid_size,
    )


if __name__ == "__main__":
    asyncio.run(main())