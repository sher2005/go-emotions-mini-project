from __future__ import annotations

from typing import Any

import torch
from torch import nn
from transformers import AutoModel


class BertBaselineClassifier(nn.Module):
    def __init__(self, model_name: str, num_labels: int) -> None:
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.hidden_size = self.bert.config.hidden_size
        self.num_labels = num_labels
        self.classifier = nn.Linear(self.hidden_size, num_labels)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        encoder_outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True,
        )
        cls_embedding = encoder_outputs.last_hidden_state[:, 0, :]
        logits = self.classifier(cls_embedding)
        return {
            "logits": logits,
            "attention_weights": None,
        }
