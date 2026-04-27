#!/usr/bin/env python
"""
Supervised fine-tuning trainer for Beyond Semantics.

Trains a HuggingFace causal LM on tokenized A* trace data (maze or sokoban).
Each run is identified by a SHA-256 hash over its merged config so identical
runs share an output directory and can resume from the latest checkpoint.
"""
import argparse
import logging
import os
import sys

import torch
import wandb
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

from trainer_utils import config_utils, data_utils, gpu_utils, logging_utils


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SFT Trainer")
    parser.add_argument("--data_set", type=str, required=True,
                        help="Dataset identifier; expected files: "
                             "{data_dir}/train_{data_set}.jsonl and {data_dir}/test_{data_set}.jsonl")
    parser.add_argument("--data_dir", type=str,
                        default=os.environ.get("DATA_DIR", "./data/datasets"),
                        help="Directory containing train/test JSONL files (env: DATA_DIR)")
    parser.add_argument("--output_dir", type=str,
                        default=os.environ.get("OUTPUT_DIR", "./outputs"),
                        help="Base directory for checkpoints, logs, and final models (env: OUTPUT_DIR)")
    parser.add_argument("--config_file", type=str,
                        default="config/default_config.json",
                        help="Path to default config JSON file")
    parser.add_argument("--model_name", type=str, default="",
                        help="Model name suffix; the initialized model is read from "
                             "{output_dir}/models/init{model_name}")
    parser.add_argument("--tokenizer_dir", type=str, default="./data/tokenizer",
                        help="Tokenizer directory")
    parser.add_argument("--precision", type=str, default="bf16",
                        choices=["bf16", "fp16"],
                        help="Mixed-precision dtype for training")
    parser.add_argument("--max_position_embeddings", type=int, default=4096,
                        help="Maximum sequence length")
    parser.add_argument("--effective_train_batch_size", type=int,
                        help="Effective (global) training batch size")
    parser.add_argument("--effective_eval_batch_size", type=int,
                        help="Effective (global) evaluation batch size")
    parser.add_argument("--solution_only", action="store_true",
                        help="Train on solution tokens only (skip the reasoning trace)")
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--train_seed", type=int, help="Random seed for training")
    parser.add_argument("--init_seed", type=int, help="Random seed for model initialization")
    epochs_or_steps = parser.add_mutually_exclusive_group()
    epochs_or_steps.add_argument("--num_train_epochs", type=int)
    epochs_or_steps.add_argument("--max_steps", type=int)
    parser.add_argument("--tmp", action="store_true",
                        help="Use a temporary output dir and skip the dirty-git check")
    return parser.parse_args()


def main():
    args = parse_args()

    commit_hash = config_utils.ensure_git_clean(args.tmp)

    config = config_utils.load_default_config(args.config_file)
    config = config_utils.override_config_with_cli(config, args)
    config["commit_hash"] = commit_hash
    config["model_name"] = args.model_name
    config["precision"] = args.precision
    config["solution_only"] = args.solution_only
    config_hash = config_utils.compute_config_hash(config, args.tmp)

    log_dir = os.path.join(args.output_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s:%(message)s",
        handlers=[
            logging.FileHandler(os.path.join(log_dir, f"sft_trainer_{config_hash}.log"), mode="a"),
            logging.StreamHandler(sys.stdout),
        ],
    )

    base_dir = os.path.join(args.output_dir, "tmp" if args.tmp else "models", config_hash)
    config_utils.create_output_dirs(base_dir)
    config_utils.write_config_file(config, os.path.join(base_dir, "config.json"))

    run_name = config_utils.sanitize_run_name(
        "sft-" + "-".join(f"{k}-{v}" for k, v in sorted(config.items())) + f"-config_hash_{config_hash}"
    )

    rank = int(os.environ.get("RANK", "0"))
    if rank == 0:
        wandb.login()
        wandb.init(project=os.environ.get("WANDB_PROJECT", "beyond-semantics"), name=run_name, config=config)
    else:
        wandb.init(mode="disabled")

    per_device_train_batch_size = gpu_utils.get_per_device_batch_size(config["effective_train_batch_size"])
    per_device_eval_batch_size = gpu_utils.get_per_device_batch_size(config["effective_eval_batch_size"])

    num_workers = int(os.environ.get("DATALOADER_NUM_WORKERS", "16"))
    logging.info(f"Using {num_workers} DataLoader worker(s) per process")

    set_seed(config["train_seed"])

    tokenizer = data_utils.get_tokenizer(args.tokenizer_dir)

    init_model_dir = os.path.join(args.output_dir, "models", f"init{config['model_name']}")
    model_cfg = AutoConfig.from_pretrained(init_model_dir, trust_remote_code=True)
    set_seed(config["init_seed"])
    model = AutoModelForCausalLM.from_config(model_cfg, torch_dtype=torch.float32, trust_remote_code=True)
    model.config.pad_token_id = tokenizer.pad_token_id

    train_dataset, eval_dataset = data_utils.get_datasets(
        tokenizer,
        config["data_set"],
        data_dir=args.data_dir,
        max_length=args.max_position_embeddings,
        solution_only=args.solution_only,
    )
    data_collator = data_utils.get_data_collator(tokenizer)

    ta_kwargs = {
        "output_dir": os.path.join(base_dir, "checkpoints"),
        "per_device_train_batch_size": per_device_train_batch_size,
        "per_device_eval_batch_size": per_device_eval_batch_size,
        "warmup_steps": config["warmup_steps"],
        "weight_decay": config["weight_decay"],
        "learning_rate": config["learning_rate"],
        "logging_dir": os.path.join(base_dir, "tb_logs"),
        "logging_steps": config["logging_steps"],
        "save_steps": config["save_steps"],
        "eval_strategy": config["eval_strategy"],
        "eval_steps": config["eval_steps"],
        "load_best_model_at_end": config["load_best_model_at_end"],
        "save_total_limit": config["save_total_limit"],
        "gradient_accumulation_steps": config["gradient_accumulation_steps"],
        "report_to": "wandb",
        "run_name": run_name,
        "seed": config["train_seed"],
        "dataloader_pin_memory": True,
        "dataloader_num_workers": num_workers,
        "log_level": "info",
        "optim": "adamw_torch_fused",
        "torch_compile": True,
        "bf16": config["precision"] == "bf16",
        "fp16": config["precision"] == "fp16",
    }
    if "num_train_epochs" in config:
        ta_kwargs["num_train_epochs"] = config["num_train_epochs"]
    if "max_steps" in config:
        ta_kwargs["max_steps"] = config["max_steps"]
    training_args = TrainingArguments(**ta_kwargs)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        callbacks=[logging_utils.LogStepTimeCallback()],
    )

    last_ckpt = get_last_checkpoint(training_args.output_dir)
    trainer.train(resume_from_checkpoint=last_ckpt)
    final_dir = os.path.join(base_dir, "final_model")
    trainer.save_model(final_dir)
    print(f"Final model saved to {final_dir}")


if __name__ == "__main__":
    main()
