"""Residual VQ (DESIGN.md §6.4).

Coarse-to-fine personalization: M stages of flat VQ, each quantizing the
residual left by the previous stage. Effective vocabulary K^M from M*K
parameters. Only reach for this after flat VQ (vq.py, M=1) is validated —
the doc is explicit: "Start flat for the first working result; upgrade to
RVQ after."
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from compiler.codebook.vq import VectorQuantizer


class ResidualVQ(nn.Module):
    def __init__(self, num_stages: int, num_codes: int, code_dim: int, **vq_kwargs):
        super().__init__()
        self.num_stages = num_stages
        self.stages = nn.ModuleList(
            [VectorQuantizer(num_codes=num_codes, code_dim=code_dim, **vq_kwargs) for _ in range(num_stages)]
        )

    def forward(self, z_e: Tensor) -> tuple[Tensor, list[Tensor], Tensor]:
        """Returns (z_q summed across stages, per-stage code indices, total vq_loss)."""
        residual = z_e
        z_q_total = torch.zeros_like(z_e)
        indices_per_stage: list[Tensor] = []
        total_loss = z_e.new_tensor(0.0)
        for stage in self.stages:
            z_q_stage, indices, loss = stage(residual)
            z_q_total = z_q_total + z_q_stage
            residual = residual - z_q_stage.detach()
            indices_per_stage.append(indices)
            total_loss = total_loss + loss
        return z_q_total, indices_per_stage, total_loss

    @torch.no_grad()
    def kmeans_init(self, warmup_batch: Tensor, n_iters: int = 10) -> None:
        residual = warmup_batch
        for stage in self.stages:
            stage.kmeans_init(residual, n_iters=n_iters)
            z_q, _, _ = stage(residual)
            residual = residual - z_q
