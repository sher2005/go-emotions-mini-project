from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.optim.lr_scheduler import LambdaLR
from tqdm.auto import tqdm
from transformers import get_linear_schedule_with_warmup

from .metrics import compute_metrics, tune_thresholds_for_macro_f1


def build_scheduler(
    optimizer,
    total_steps: int,
    scheduler_name: str = "slanted_triangular",
    warmup_ratio: float = 0.1,
    cut_frac: float = 0.1,
    ratio: float = 32.0,
):
    total_steps = max(int(total_steps), 1)

    if scheduler_name == "linear_warmup_decay":
        warmup_steps = int(total_steps * warmup_ratio)
        return get_linear_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )

    if scheduler_name != "slanted_triangular":
        raise ValueError(f"Unsupported scheduler_name: {scheduler_name}")

    cut = max(1, int(total_steps * cut_frac))
    ratio = float(ratio)

    def lr_lambda(current_step: int) -> float:
        step = min(current_step + 1, total_steps)
        if step < cut:
            proportion = step / cut
        else:
            decay_steps = max(1, total_steps - cut)
            proportion = 1.0 - (step - cut) / decay_steps
        return (1.0 + proportion * (ratio - 1.0)) / ratio

    return LambdaLR(optimizer, lr_lambda)


def train_one_epoch(
    model,
    dataloader,
    optimizer,
    scheduler,
    loss_fn,
    device: torch.device,
    log_every: int = 50,
    logger=None,
) -> float:
    model.train()
    running_loss = 0.0

    progress_bar = tqdm(dataloader, desc="Training", leave=False)
    for step, batch in enumerate(progress_bar, start=1):
        labels = batch["labels"].to(device).float()
        inputs = {
            key: value.to(device)
            for key, value in batch.items()
            if key != "labels"
        }

        optimizer.zero_grad(set_to_none=True)
        outputs = model(**inputs)
        loss = loss_fn(outputs["logits"], labels)
        loss.backward()
        optimizer.step()
        scheduler.step()

        running_loss += loss.item()
        average_loss = running_loss / step
        progress_bar.set_postfix(loss=f"{average_loss:.4f}")

        if logger is not None and (step % log_every == 0 or step == len(dataloader)):
            logger.info("step=%d/%d train_loss=%.4f", step, len(dataloader), average_loss)

    return running_loss / max(len(dataloader), 1)


@torch.no_grad()
def evaluate_model(
    model,
    dataloader,
    device: torch.device,
    label_names: list[str],
    threshold: float | list[float] | np.ndarray | None = 0.5,
    top_ks: tuple[int, ...] | list[int] = (1, 3),
    loss_fn=None,
    tune_thresholds: bool = False,
    label_report_k: int = 10,
    threshold_source: str | None = None,
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    all_probabilities = []
    all_labels = []

    progress_bar = tqdm(dataloader, desc="Evaluating", leave=False)
    for batch in progress_bar:
        labels = batch["labels"].to(device).float()
        inputs = {
            key: value.to(device)
            for key, value in batch.items()
            if key != "labels"
        }

        outputs = model(**inputs)
        logits = outputs["logits"]
        probabilities = torch.sigmoid(logits)

        if loss_fn is not None:
            total_loss += loss_fn(logits, labels).item()

        all_probabilities.append(probabilities.cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    probabilities_array = np.concatenate(all_probabilities, axis=0)
    labels_array = np.concatenate(all_labels, axis=0)
    selected_thresholds = threshold
    if tune_thresholds:
        default_threshold = float(threshold) if threshold is not None else 0.5
        selected_thresholds = tune_thresholds_for_macro_f1(
            probabilities=probabilities_array,
            labels=labels_array,
            label_names=label_names,
            default_threshold=default_threshold,
        )
        threshold_source = threshold_source or "validation_macro_f1_tuned"
    else:
        threshold_source = threshold_source or "provided"

    metrics = compute_metrics(
        probabilities=probabilities_array,
        labels=labels_array,
        label_names=label_names,
        threshold=selected_thresholds,
        top_ks=top_ks,
        label_report_k=label_report_k,
    )

    if loss_fn is not None:
        metrics["loss"] = total_loss / max(len(dataloader), 1)

    metrics["threshold_source"] = threshold_source
    return metrics
