"""
Dataset, tokenizer, and data-collator utilities for the SFT trainer.
"""
import json
import logging
import os
from typing import Callable, Dict, List, Tuple

import torch
from torch.utils.data import Dataset
from transformers import DataCollatorWithPadding
from transformers.tokenization_utils_fast import PreTrainedTokenizerFast


class TaskDataset(Dataset):
    def __init__(
        self,
        tokenizer: PreTrainedTokenizerFast,
        data_path: str,
        max_length: int = 4096,
        solution_only: bool = False,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.solution_only = solution_only
        self.examples = []
        with open(data_path, "r") as f:
            for line in f:
                self.examples.append(json.loads(line))
        logging.info(f"Loaded {len(self.examples)} examples from {data_path}")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        example = self.examples[idx]
        full_text = f"<|bos|> {example['text']} <|eos|>"
        tokens = full_text.split()
        reasoning_idx = tokens.index("reasoning")
        if self.solution_only:
            solution_idx = tokens.index("solution")
            prompt_tokens = tokens[:reasoning_idx] + ["solution"]
            completion_tokens = tokens[solution_idx + 1:]
        else:
            prompt_tokens = tokens[: reasoning_idx + 1]
            completion_tokens = tokens[reasoning_idx + 1:]

        prompt = " ".join(prompt_tokens)
        completion = " ".join(completion_tokens)

        prompt_ids = self.tokenizer.encode(prompt)
        completion_ids = self.tokenizer.encode(completion)
        input_ids = prompt_ids + completion_ids

        if len(input_ids) > self.max_length:
            raise ValueError(
                f"Example {idx}: sequence length {len(input_ids)} exceeds max_length {self.max_length}"
            )

        attention_mask = [1] * len(input_ids)
        labels = list(input_ids)
        for i in range(len(prompt_ids)):
            labels[i] = -100

        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def get_tokenizer(tokenizer_dir: str = "./data/tokenizer") -> PreTrainedTokenizerFast:
    tokenizer = PreTrainedTokenizerFast.from_pretrained(tokenizer_dir)
    if tokenizer.pad_token is None:
        raise ValueError(
            "Tokenizer does not have a pad_token. Please check your tokenizer generation code."
        )
    tokenizer.pad_token_id = tokenizer.convert_tokens_to_ids(tokenizer.pad_token)
    return tokenizer


def get_datasets(
    tokenizer: PreTrainedTokenizerFast,
    data_set: str,
    data_dir: str = "./data/datasets",
    max_length: int = 4096,
    solution_only: bool = False,
) -> Tuple[Dataset, Dataset]:
    domain_name = data_set.split("_")[0]
    if domain_name not in ("maze", "sokoban"):
        raise ValueError(f"Unknown domain: {domain_name}")
    train_path = os.path.join(data_dir, f"train_{data_set}.jsonl")
    eval_path = os.path.join(data_dir, f"test_{data_set}.jsonl")
    train_dataset = TaskDataset(tokenizer, train_path, max_length=max_length, solution_only=solution_only)
    eval_dataset = TaskDataset(tokenizer, eval_path, max_length=max_length, solution_only=solution_only)
    return train_dataset, eval_dataset


def get_data_collator(tokenizer: PreTrainedTokenizerFast) -> Callable:
    hf_collator = DataCollatorWithPadding(tokenizer=tokenizer, padding="longest", return_tensors="pt")

    def data_collator(features):
        unlabeled = [{k: v for k, v in f.items() if k != "labels"} for f in features]
        batch = hf_collator(unlabeled)
        labels_list = [f["labels"] for f in features]
        max_len = batch["input_ids"].size(1)
        padded_labels = [lab + [-100] * (max_len - len(lab)) for lab in labels_list]
        batch["labels"] = torch.tensor(padded_labels, dtype=torch.long)
        return batch

    return data_collator
