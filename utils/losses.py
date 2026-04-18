from __future__ import annotations

import torch
from torch import nn


class ClassBalancedBCELoss(nn.Module):
    def __init__(self, class_counts: list[int], beta: float = 0.95) -> None:
        super().__init__()
        counts = torch.tensor(class_counts, dtype=torch.float32).clamp(min=1.0)
        beta_tensor = torch.full_like(counts, beta)
        effective_num = (1.0 - torch.pow(beta_tensor, counts)) / (1.0 - beta)
        class_weights = 1.0 / effective_num
        self.register_buffer("class_weights", class_weights)
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        bce = self.bce(logits, labels)
        weighted_bce = bce * self.class_weights.unsqueeze(0)
        return weighted_bce.mean()
