from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def save_checkpoint(
    checkpoint_path: str | Path,
    model,
    optimizer,
    scheduler,
    epoch: int,
    config: dict[str, Any],
    label_names: list[str],
    metrics: dict[str, Any],
    thresholds: list[float] | None = None,
) -> None:
    state = {
        "epoch": epoch,
        "config": config,
        "label_names": label_names,
        "metrics": metrics,
        "thresholds": thresholds,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
    }
    torch.save(state, checkpoint_path)


def load_checkpoint(
    checkpoint_path: str | Path,
    model=None,
    optimizer=None,
    scheduler=None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    if model is not None:
        model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    return checkpoint
