from __future__ import annotations

from typing import Any

import numpy as np
import torch
from datasets import DatasetDict, load_dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, DataCollatorWithPadding


GOEMOTIONS_LABELS = [
    "admiration",
    "amusement",
    "anger",
    "annoyance",
    "approval",
    "caring",
    "confusion",
    "curiosity",
    "desire",
    "disappointment",
    "disapproval",
    "disgust",
    "embarrassment",
    "excitement",
    "fear",
    "gratitude",
    "grief",
    "joy",
    "love",
    "nervousness",
    "optimism",
    "pride",
    "realization",
    "relief",
    "remorse",
    "sadness",
    "surprise",
    "neutral",
]


def _resolve_label_names(dataset: DatasetDict) -> list[str]:
    label_feature = dataset["train"].features.get("labels")
    if label_feature is None:
        return GOEMOTIONS_LABELS
    if hasattr(label_feature, "feature") and hasattr(label_feature.feature, "names"):
        return list(label_feature.feature.names)
    if hasattr(label_feature, "names"):
        return list(label_feature.names)
    return GOEMOTIONS_LABELS


def _to_multi_hot(label_ids: list[int] | list[float], num_labels: int) -> list[float]:
    if len(label_ids) == num_labels and set(label_ids).issubset({0, 1, 0.0, 1.0}):
        return [float(value) for value in label_ids]

    multi_hot = np.zeros(num_labels, dtype=np.float32)
    for label_id in label_ids:
        index = int(label_id)
        if 0 <= index < num_labels:
            multi_hot[index] = 1.0
    return multi_hot.tolist()


def _tokenize_batch(
    examples: dict[str, list[Any]],
    tokenizer,
    max_length: int,
    num_labels: int,
) -> dict[str, Any]:
    tokenized = tokenizer(
        examples["text"],
        truncation=True,
        max_length=max_length,
    )
    tokenized["labels"] = [
        _to_multi_hot(label_ids, num_labels) for label_ids in examples["labels"]
    ]
    return tokenized


def _limit_split(dataset, split_name: str, max_samples: int | None):
    if max_samples is None:
        return dataset[split_name]
    limit = min(int(max_samples), len(dataset[split_name]))
    return dataset[split_name].select(range(limit))


def load_goemotions(config: dict[str, Any]) -> dict[str, Any]:
    dataset_name = config["dataset_name"]
    dataset_config_name = config.get("dataset_config_name")
    if dataset_config_name != "simplified":
        raise ValueError(
            "Paper-aligned GoEmotions experiments expect dataset_config_name='simplified'. "
            "The 'raw' config is per-rater annotation data without the standard split and is "
            "not directly comparable to the paper's reported setup."
        )
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"], use_fast=True)

    dataset = load_dataset(dataset_name, dataset_config_name)

    label_names = _resolve_label_names(dataset)
    num_labels = len(label_names)

    tokenized_dataset = dataset.map(
        lambda examples: _tokenize_batch(
            examples=examples,
            tokenizer=tokenizer,
            max_length=config["max_length"],
            num_labels=num_labels,
        ),
        batched=True,
        remove_columns=dataset["train"].column_names,
        desc="Tokenizing GoEmotions",
    )

    split_names = {
        "train": "train",
        "validation": "validation" if "validation" in tokenized_dataset else "val",
        "test": "test",
    }
    split_limits = {
        "train": config.get("max_train_samples"),
        "validation": config.get("max_validation_samples"),
        "test": config.get("max_test_samples"),
    }
    for logical_name, max_samples in split_limits.items():
        split_name = split_names[logical_name]
        tokenized_dataset[split_name] = _limit_split(
            tokenized_dataset,
            split_name=split_name,
            max_samples=max_samples,
        )

    class_counts = (
        np.asarray(tokenized_dataset["train"]["labels"], dtype=np.float32).sum(axis=0).astype(int)
    )
    tokenized_dataset.set_format(type="torch")

    return {
        "dataset": tokenized_dataset,
        "tokenizer": tokenizer,
        "label_names": label_names,
        "num_labels": num_labels,
        "class_counts": class_counts.tolist(),
        "split_names": split_names,
    }


def create_dataloaders(
    dataset_bundle: dict[str, Any],
    batch_size: int,
    num_workers: int = 0,
    train_seed: int | None = None,
) -> dict[str, DataLoader]:
    dataset = dataset_bundle["dataset"]
    tokenizer = dataset_bundle["tokenizer"]
    split_names = dataset_bundle["split_names"]
    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    pin_memory = torch.cuda.is_available()

    generator = None
    if train_seed is not None:
        generator = torch.Generator()
        generator.manual_seed(train_seed)

    loaders = {
        "train": DataLoader(
            dataset[split_names["train"]],
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collator,
            num_workers=num_workers,
            pin_memory=pin_memory,
            generator=generator,
        ),
        "validation": DataLoader(
            dataset[split_names["validation"]],
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collator,
            num_workers=num_workers,
            pin_memory=pin_memory,
        ),
        "test": DataLoader(
            dataset[split_names["test"]],
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collator,
            num_workers=num_workers,
            pin_memory=pin_memory,
        ),
    }
    return loaders
