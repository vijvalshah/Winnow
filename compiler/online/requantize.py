"""Per-interaction code reassignment (DESIGN.md §9.1, §9.3, [R-21]).

The cheap, frequent path in the continual-learning story: recompute a
user's z_e from a recency-weighted history window and re-quantize — a
forward pass + argmin, no retraining. [R-21] flags the window length as
unmeasured; this module takes it as a parameter rather than hardcoding a
guess, so it can be swept once temporally-ordered eval data (LongMemEval)
is available.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from compiler.codebook.store import CodeStack, CodeStore


@dataclass
class HistoryEntry:
    latent: Tensor  # [D] — this interaction's contribution to the user latent
    timestamp: float  # unix seconds; larger = more recent


def recency_weighted_latent(
    history: list[HistoryEntry],
    half_life_seconds: float,
    now: float,
) -> Tensor:
    """Exponential recency weighting: weight = 0.5 ** (age / half_life).
    half_life_seconds is the [R-21] parameter to sweep — "too short and the
    system is unstable; too long and it fails to adapt."
    """
    if not history:
        raise ValueError("recency_weighted_latent requires non-empty history")
    weights = []
    latents = []
    for entry in history:
        age = max(0.0, now - entry.timestamp)
        w = 0.5 ** (age / half_life_seconds) if half_life_seconds > 0 else 1.0
        weights.append(w)
        latents.append(entry.latent)
    w_tensor = torch.tensor(weights, dtype=latents[0].dtype).unsqueeze(1)  # [N, 1]
    stacked = torch.stack(latents, dim=0)  # [N, D]
    weighted_sum = (stacked * w_tensor).sum(dim=0)
    return weighted_sum / w_tensor.sum().clamp(min=1e-8)


def requantize_user(
    user_id: str,
    history: list[HistoryEntry],
    store: CodeStore,
    half_life_seconds: float,
    now: float,
    role_id: str | None = None,
) -> CodeStack:
    """Full per-interaction reassignment: recency-weight the history window,
    re-derive z_e, and re-quantize via the store (cheap — no gradient step).
    """
    z_e = recency_weighted_latent(history, half_life_seconds, now)
    return store.assign(user_id, z_e, role_id=role_id)
