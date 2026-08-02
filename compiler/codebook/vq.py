"""Flat vector quantization (DESIGN.md §6.4).

VQ-VAE loss + straight-through estimator, EMA codebook updates, dead-code
restart. These are the codec-literature training tricks the design doc
calls out (SoundStream/EnCodec/DAC) — steal them, not the LLM RL literature.
Start flat (M=1); compiler/codebook/rvq.py can wrap N of these for residual
VQ once flat training is validated (M6 gate).
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class VectorQuantizer(nn.Module):
    def __init__(
        self,
        num_codes: int,
        code_dim: int,
        commitment_beta: float = 0.25,
        ema_decay: float = 0.99,
        dead_code_threshold: float = 1.0,
    ):
        super().__init__()
        self.num_codes = num_codes
        self.code_dim = code_dim
        self.beta = commitment_beta
        self.decay = ema_decay
        self.dead_code_threshold = dead_code_threshold

        embed = torch.randn(num_codes, code_dim)
        self.register_buffer("embed", embed)
        self.register_buffer("ema_cluster_size", torch.zeros(num_codes))
        self.register_buffer("ema_embed_sum", embed.clone())
        self._kmeans_initialized = False

    @torch.no_grad()
    def kmeans_init(self, warmup_batch: Tensor, n_iters: int = 10) -> None:
        """k-means init from encoder outputs on a warmup batch (§6.4 mitigation)."""
        x = warmup_batch.detach()
        n = x.shape[0]
        if n < self.num_codes:
            # not enough warmup samples to seed every code; leave random init
            self._kmeans_initialized = True
            return
        perm = torch.randperm(n)[: self.num_codes]
        centers = x[perm].clone()
        for _ in range(n_iters):
            dists = torch.cdist(x, centers)
            assign = dists.argmin(dim=1)
            for k in range(self.num_codes):
                mask = assign == k
                if mask.any():
                    centers[k] = x[mask].mean(dim=0)
        self.embed.copy_(centers)
        self.ema_embed_sum.copy_(centers)
        self.ema_cluster_size.fill_(n / self.num_codes)
        self._kmeans_initialized = True

    def forward(self, z_e: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """z_e: [B, D] -> (z_q straight-through, code_indices [B], vq_loss scalar)."""
        dists = torch.cdist(z_e.unsqueeze(0), self.embed.unsqueeze(0)).squeeze(0)  # [B, K]
        indices = dists.argmin(dim=1)  # [B]
        z_q = self.embed[indices]  # [B, D]

        codebook_loss = nn.functional.mse_loss(z_q, z_e.detach())
        commitment_loss = nn.functional.mse_loss(z_e, z_q.detach())
        vq_loss = codebook_loss + self.beta * commitment_loss

        if self.training:
            self._ema_update(z_e.detach(), indices)

        z_q_st = z_e + (z_q - z_e).detach()  # straight-through estimator
        return z_q_st, indices, vq_loss

    @torch.no_grad()
    def _ema_update(self, z_e: Tensor, indices: Tensor) -> None:
        one_hot = nn.functional.one_hot(indices, self.num_codes).float()  # [B, K]
        cluster_size = one_hot.sum(dim=0)  # [K]
        embed_sum = one_hot.t() @ z_e  # [K, D]

        self.ema_cluster_size.mul_(self.decay).add_(cluster_size, alpha=1 - self.decay)
        self.ema_embed_sum.mul_(self.decay).add_(embed_sum, alpha=1 - self.decay)

        n = self.ema_cluster_size.sum()
        smoothed = (self.ema_cluster_size + 1e-5) / (n + self.num_codes * 1e-5) * n
        self.embed.copy_(self.ema_embed_sum / smoothed.unsqueeze(1).clamp(min=1e-8))

        self._restart_dead_codes(z_e)

    @torch.no_grad()
    def _restart_dead_codes(self, z_e: Tensor) -> None:
        dead = self.ema_cluster_size < self.dead_code_threshold
        n_dead = int(dead.sum().item())
        if n_dead == 0 or z_e.shape[0] == 0:
            return
        replacement_idx = torch.randint(0, z_e.shape[0], (n_dead,))
        self.embed[dead] = z_e[replacement_idx]
        self.ema_embed_sum[dead] = z_e[replacement_idx]
        self.ema_cluster_size[dead] = 1.0

    @torch.no_grad()
    def usage_histogram(self) -> Tensor:
        return self.ema_cluster_size.clone()

    @torch.no_grad()
    def perplexity(self) -> float:
        probs = self.ema_cluster_size / self.ema_cluster_size.sum().clamp(min=1e-8)
        probs = probs.clamp(min=1e-10)
        entropy = -(probs * probs.log()).sum()
        return float(torch.exp(entropy).item())
