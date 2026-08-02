"""S3: joint retention + codebook training (DESIGN.md §8, stage S3).

Gate (§14): "healthy codebook usage, no collapse." Trains the retention
head (continuing S1's objective) and the VQ codebook together — the VQ
layer's own EMA update + straight-through estimator (codebook/vq.py) handles
the codebook's gradient path; this trainer just combines the two losses and
exposes the usage/perplexity diagnostics the gate needs, per §6.4's warning:
"Log codebook usage histogram and perplexity every epoch. Concentration on
a few codes means the run is dead regardless of the loss curve."

Staged unfreezing per [R-18]: backbone stays frozen (as in S1/S2). Retention
head continues training; codebook trains for the first time here.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.optim import AdamW

from compiler.codebook.vq import VectorQuantizer
from compiler.encoder.backbone import Backbone
from compiler.encoder.retention import RetentionHead
from compiler.train.s1_retention import S1Example


@dataclass
class S3Config:
    lr: float = 2e-5
    epochs: int = 3
    batch_size: int = 8
    vq_loss_weight: float = 1.0
    warmup_kmeans: bool = True


@dataclass
class EpochDiagnostics:
    epoch: int
    mean_retention_loss: float
    mean_vq_loss: float
    perplexity: float
    usage_histogram: list[float]

    def is_collapsed(self, min_perplexity_fraction: float = 0.1) -> bool:
        """Cheap collapse heuristic: perplexity should be a non-trivial
        fraction of num_codes. A perplexity near 1 means effectively one
        code is used regardless of input — dead regardless of the loss curve.
        """
        num_codes = len(self.usage_histogram)
        return self.perplexity <= max(1.0, min_perplexity_fraction * num_codes)


class S3Trainer:
    def __init__(
        self,
        backbone: Backbone,
        retention: RetentionHead,
        vq: VectorQuantizer,
        config: S3Config,
    ):
        self.backbone = backbone
        self.retention = retention
        self.vq = vq
        self.config = config
        self.projection: nn.Module
        if backbone.hidden_size == vq.code_dim:
            self.projection = nn.Identity()
        else:
            self.projection = nn.Linear(backbone.hidden_size, vq.code_dim)

        for p in self.backbone.model.parameters():
            p.requires_grad_(False)

        params = list(self.retention.parameters()) + list(self.projection.parameters())
        self.optimizer = AdamW(params, lr=config.lr)

    def _labels_to_grid(self, token_labels: list[list[int]], attention_mask: torch.Tensor) -> torch.Tensor:
        seq_len = attention_mask.shape[1]
        batch = torch.zeros(len(token_labels), seq_len)
        for i, labels in enumerate(token_labels):
            n = min(len(labels), seq_len)
            batch[i, :n] = torch.tensor(labels[:n], dtype=torch.float)
        return batch.to(attention_mask.device)

    def _maybe_kmeans_warmup(self, examples: list[S1Example]) -> None:
        if not self.config.warmup_kmeans:
            return
        texts = [e.text for e in examples[: max(32, self.config.batch_size)]]
        with torch.no_grad():
            batch = self.backbone.encode_eval(texts)
            z = self.projection(batch.pooled)
        self.vq.kmeans_init(z)

    def train_step(self, texts: list[str], token_labels: list[list[int]]) -> tuple[float, float]:
        self.retention.train()
        self.vq.train()
        batch = self.backbone.forward(texts)
        labels = self._labels_to_grid(token_labels, batch.attention_mask)
        retention_loss = self.retention.loss(batch.hidden_states, labels, batch.attention_mask)

        z_e = self.projection(batch.pooled)
        _, _, vq_loss = self.vq(z_e)

        loss = retention_loss + self.config.vq_loss_weight * vq_loss
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return float(retention_loss.item()), float(vq_loss.item())

    def fit(self, examples: list[S1Example]) -> list[EpochDiagnostics]:
        self._maybe_kmeans_warmup(examples)

        diagnostics: list[EpochDiagnostics] = []
        n = len(examples)
        bs = self.config.batch_size
        for epoch in range(self.config.epochs):
            ret_losses, vq_losses = [], []
            for i in range(0, n, bs):
                chunk = examples[i : i + bs]
                r_loss, v_loss = self.train_step([e.text for e in chunk], [e.labels for e in chunk])
                ret_losses.append(r_loss)
                vq_losses.append(v_loss)

            diagnostics.append(
                EpochDiagnostics(
                    epoch=epoch,
                    mean_retention_loss=sum(ret_losses) / len(ret_losses),
                    mean_vq_loss=sum(vq_losses) / len(vq_losses),
                    perplexity=self.vq.perplexity(),
                    usage_histogram=self.vq.usage_histogram().tolist(),
                )
            )
        return diagnostics
