from dataclasses import dataclass
from typing import Dict, Tuple

from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, DataCollatorWithPadding


@dataclass
class DataBundle:
    train_loader: DataLoader
    eval_loader: DataLoader
    tokenizer: AutoTokenizer
    num_labels: int
    metric_name: str = "accuracy"


def _build_text(example: Dict, dataset_name: str) -> str:
    if dataset_name == "sst2":
        return example["sentence"]
    if dataset_name == "ag_news":
        return f'{example["title"]} {example["description"]}'
    raise ValueError(f"Unsupported dataset: {dataset_name}")


def create_dataloaders(
    dataset_name: str,
    model_name: str,
    max_length: int,
    batch_size: int,
    num_workers: int = 0,
) -> DataBundle:
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    raw = load_dataset(dataset_name)

    if dataset_name == "sst2":
        train_ds = raw["train"]
        eval_ds = raw["validation"]
        num_labels = 2
    elif dataset_name == "ag_news":
        train_ds = raw["train"]
        eval_ds = raw["test"]
        num_labels = 4
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    def _tokenize(example: Dict) -> Dict:
        text = _build_text(example, dataset_name)
        encoded = tokenizer(
            text,
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        encoded["labels"] = example["label"]
        return encoded

    train_ds = train_ds.map(_tokenize, remove_columns=train_ds.column_names)
    eval_ds = eval_ds.map(_tokenize, remove_columns=eval_ds.column_names)

    collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=num_workers,
    )
    eval_loader = DataLoader(
        eval_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=num_workers,
    )
    return DataBundle(
        train_loader=train_loader,
        eval_loader=eval_loader,
        tokenizer=tokenizer,
        num_labels=num_labels,
    )
