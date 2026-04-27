"""
Build an initial HuggingFace causal-LM checkpoint sized to our custom tokenizer.

We load the base model's *config* (architecture + dims), swap in the custom
vocab/special-token IDs and a new max_position_embeddings, then save fresh
random weights to disk for the SFT trainer to load.
"""
import argparse
import os

from transformers import AutoConfig, AutoModelForCausalLM
from transformers.tokenization_utils_fast import PreTrainedTokenizerFast


def count_params(m) -> int:
    return sum(p.numel() for p in m.parameters())


def create_custom_model(
    tokenizer_dir: str,
    model_path: str,
    model_save_dir: str,
    max_position_embeddings: int = 4096,
):
    tokenizer = PreTrainedTokenizerFast.from_pretrained(tokenizer_dir)
    vocab_size = len(tokenizer)
    print(f"Initializing model ({model_path}) with vocab_size = {vocab_size}")

    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    config.vocab_size = vocab_size
    if max_position_embeddings:
        config.max_position_embeddings = max_position_embeddings
    config.pad_token_id = tokenizer.pad_token_id
    config.bos_token_id = tokenizer.bos_token_id
    config.eos_token_id = tokenizer.eos_token_id
    config.unk_token_id = tokenizer.unk_token_id

    model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
    os.makedirs(model_save_dir, exist_ok=True)
    model.save_pretrained(model_save_dir)
    print(f"Saved {count_params(model) / 1e6:.2f}M-param model to {model_save_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Create and save a randomly-initialized causal LM with a custom tokenizer"
    )
    parser.add_argument("--tokenizer_dir", type=str, default="./data/tokenizer",
                        help="Directory where the custom tokenizer was saved")
    parser.add_argument("--model_path", type=str, default="Qwen/Qwen2.5-0.5B",
                        help="Base model identifier (HF) whose architecture to clone")
    parser.add_argument("--model_save_dir", type=str, required=True,
                        help="Directory to save the new initial model")
    parser.add_argument("--max_position_embeddings", type=int, default=4096,
                        help="Max context length to bake into the new config")
    args = parser.parse_args()

    create_custom_model(
        tokenizer_dir=args.tokenizer_dir,
        model_path=args.model_path,
        model_save_dir=args.model_save_dir,
        max_position_embeddings=args.max_position_embeddings,
    )
