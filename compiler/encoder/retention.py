"""Retention head (DESIGN.md §6.3).

Per-token keep/drop classifier over trunk hidden states. Inference keeps
the ceil(rho*N) highest-probability tokens and emits them in ORIGINAL
ORDER — LLMLingua-2 does this, not score-order, and it's an easy mistake
to invert (see §5.3 step 6).
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class RetentionHead(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.linear = nn.Linear(hidden_size, 1)

    def logits(self, hidden_states: Tensor) -> Tensor:
        """hidden_states: [B, T, H] -> [B, T] keep logits."""
        return self.linear(hidden_states).squeeze(-1)

    def probs(self, hidden_states: Tensor) -> Tensor:
        return torch.sigmoid(self.logits(hidden_states))

    def loss(self, hidden_states: Tensor, labels: Tensor, attention_mask: Tensor) -> Tensor:
        """Supervised BCE against teacher labels (§7.2 S1), masked to real tokens.

        labels: [B, T] float in {0,1}. attention_mask: [B, T].
        """
        logits = self.logits(hidden_states)
        loss = nn.functional.binary_cross_entropy_with_logits(logits, labels.float(), reduction="none")
        mask = attention_mask.float()
        return (loss * mask).sum() / mask.sum().clamp(min=1.0)

    @torch.no_grad()
    def select(
        self,
        hidden_states: Tensor,
        attention_mask: Tensor,
        rho: float,
    ) -> list[list[int]]:
        """Return, per example, the sorted token indices to keep at retention rate rho.

        Order-preserving: indices are returned in ascending (original) order,
        not by descending score.
        """
        probs = self.probs(hidden_states)  # [B, T]
        probs = probs.masked_fill(attention_mask == 0, float("-inf"))
        batch_indices: list[list[int]] = []
        for b in range(probs.shape[0]):
            n_real = int(attention_mask[b].sum().item())
            k = max(1, math.ceil(rho * n_real))
            row = probs[b]
            top_idx = torch.topk(row, k=min(k, n_real)).indices
            batch_indices.append(sorted(top_idx.tolist()))
        return batch_indices
