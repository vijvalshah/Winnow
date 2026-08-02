"""GRPO-style group-relative advantage (DESIGN.md §6.6).

"GRPO-style group-relative advantage avoids a value network entirely —
sample G full trajectories per input: A_i = (r_i - mean(r_1..G)) / std(r_1..G).
This is attractive here: it handles both decision points uniformly and
needs no critic." Generic over any per-group reward tensor — used by the
routing head (S4/S5) and, per [R-6], possibly retention (recommended split
is straight-through/Gumbel for the codebook, GRPO for routing and retention
— unvalidated, don't assume the split is optimal).
"""

from __future__ import annotations

import torch
from torch import Tensor


def group_relative_advantage(rewards: Tensor, eps: float = 1e-6) -> Tensor:
    """rewards: [G] (or [B, G] for batched groups) -> normalized advantage
    of the same shape. Zero-variance groups (all rewards identical) get
    zero advantage rather than a divide-by-zero blowup.
    """
    mean = rewards.mean(dim=-1, keepdim=True)
    std = rewards.std(dim=-1, keepdim=True)
    return (rewards - mean) / (std + eps)


def policy_gradient_loss(
    log_probs: Tensor,
    advantages: Tensor,
    entropy: Tensor | None = None,
    entropy_coef: float = 0.01,
) -> Tensor:
    """Standard REINFORCE/GRPO objective: -E[advantage * log_prob], with an
    optional entropy bonus to keep the policy from collapsing prematurely
    (useful early in routing-head training since the action space is
    discrete and a bad init can quickly zero out exploration).

    log_probs, advantages: [N] (flattened across batch and group). Detach
    advantages before use — they are a fixed target for this step's policy
    gradient, not something to backprop through.
    """
    pg_loss = -(advantages.detach() * log_probs).mean()
    if entropy is not None:
        pg_loss = pg_loss - entropy_coef * entropy.mean()
    return pg_loss
