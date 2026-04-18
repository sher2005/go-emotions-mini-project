from __future__ import annotations

from typing import Any

import torch
from torch import nn
from transformers import AutoModel


class LabelAwareBertClassifier(nn.Module):
    def __init__(self, model_name: str, label_names: list[str], tokenizer) -> None:
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.hidden_size = self.bert.config.hidden_size
        self.num_labels = len(label_names)
        self.label_names = label_names

        self.attention_weight = nn.Parameter(
            torch.empty(self.hidden_size, self.hidden_size)
        )
        nn.init.xavier_uniform_(self.attention_weight)

        initial_label_embeddings = self._build_label_embeddings(label_names, tokenizer)
        self.label_embeddings = nn.Parameter(initial_label_embeddings)

        # Shared classifier applied to every label-specific representation.
        self.classifier = nn.Linear(self.hidden_size * 2, 1)

    def _build_label_embeddings(self, label_names: list[str], tokenizer) -> torch.Tensor:
        embedding_layer = self.bert.get_input_embeddings()
        label_vectors = []

        with torch.no_grad():
            for label_name in label_names:
                token_ids = tokenizer(
                    label_name.replace("_", " "),
                    add_special_tokens=False,
                )["input_ids"]
                if not token_ids:
                    token_ids = [tokenizer.unk_token_id]
                token_tensor = torch.tensor(token_ids, dtype=torch.long)
                label_vector = embedding_layer(token_tensor).mean(dim=0)
                label_vectors.append(label_vector)

        return torch.stack(label_vectors, dim=0)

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

        token_embeddings = encoder_outputs.last_hidden_state
        cls_embedding = token_embeddings[:, 0, :]

        projected_tokens = torch.matmul(token_embeddings, self.attention_weight.T)
        attention_scores = torch.einsum(
            "cd,bld->bcl",
            self.label_embeddings,
            projected_tokens,
        )

        mask = attention_mask.unsqueeze(1).bool()
        attention_scores = attention_scores.masked_fill(
            ~mask,
            torch.finfo(attention_scores.dtype).min,
        )
        attention_weights = torch.softmax(attention_scores, dim=-1)

        label_representations = torch.einsum(
            "bcl,bld->bcd",
            attention_weights,
            token_embeddings,
        )
        cls_expanded = cls_embedding.unsqueeze(1).expand(-1, self.num_labels, -1)
        combined = torch.cat([label_representations, cls_expanded], dim=-1)

        logits = self.classifier(combined).squeeze(-1)
        return {
            "logits": logits,
            "attention_weights": attention_weights,
        }
