"""S1: supervised retention head training (DESIGN.md §8, stage S1).

Gate: match LLMLingua-2 at 2x compression on the target benchmark (M3).
Trains ONLY the retention head + a thin projection on top of the FROZEN
backbone by default — set train_backbone=True only once S1 alone is not
enough (staged unfreezing per [R-18], do not jointly train from scratch).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.optim import AdamW

from compiler.encoder.backbone import Backbone
from compiler.encoder.retention import RetentionHead


@dataclass
class S1Example:
    text: str  # concatenated query + candidate spans
    labels: list[int]  # per-char-offset-mapped token label; built by teacher_retention.py


@dataclass
class S1Config:
    lr: float = 2e-5
    epochs: int = 3
    batch_size: int = 8
    train_backbone: bool = False
    device: str | None = None


class S1Trainer:
    def __init__(self, backbone: Backbone, retention: RetentionHead, config: S1Config):
        self.backbone = backbone
        self.retention = retention
        self.config = config
        if not config.train_backbone:
            for p in self.backbone.model.parameters():
                p.requires_grad_(False)
        params = list(self.retention.parameters())
        if config.train_backbone:
            params += list(self.backbone.model.parameters())
        self.optimizer = AdamW(params, lr=config.lr)

    def _labels_to_token_grid(self, texts: list[str], token_labels: list[list[int]], offsets, attention_mask) -> torch.Tensor:
        """token_labels are already per-token (aligned by the caller/teacher
        pipeline); this just pads/truncates to the batch's token grid.
        """
        seq_len = attention_mask.shape[1]
        batch = torch.zeros(len(texts), seq_len)
        for i, labels in enumerate(token_labels):
            n = min(len(labels), seq_len)
            batch[i, :n] = torch.tensor(labels[:n], dtype=torch.float)
        return batch.to(attention_mask.device)

    def train_step(self, texts: list[str], token_labels: list[list[int]]) -> float:
        self.retention.train()
        if self.config.train_backbone:
            self.backbone.model.train()
        batch = self.backbone.forward(texts)
        labels = self._labels_to_token_grid(texts, token_labels, batch.offsets, batch.attention_mask)
        loss = self.retention.loss(batch.hidden_states, labels, batch.attention_mask)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return float(loss.item())

    def fit(self, examples: list[S1Example]) -> list[float]:
        losses = []
        n = len(examples)
        bs = self.config.batch_size
        for epoch in range(self.config.epochs):
            for i in range(0, n, bs):
                chunk = examples[i : i + bs]
                texts = [e.text for e in chunk]
                labels = [e.labels for e in chunk]
                losses.append(self.train_step(texts, labels))
        return losses
