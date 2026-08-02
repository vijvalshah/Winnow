"""Budget constraint on compression rate (DESIGN.md §6.5).

Two variants: TACO-RL's hard-tolerance form (reward zeroed/penalized outside
a tolerance band around the target rate) and a Lagrangian relaxation with
smoother gradients. Both are provided since the doc calls the choice an
ablation (§13.5 item 8 covers reward metric M; this is the separate budget-
penalty ablation implied by §6.5's "deserves an ablation" note).
"""

from __future__ import annotations

import math


def hard_tolerance_penalty(
    reward: float,
    compressed_len: int,
    original_len: int,
    rho: float,
    tolerance: float,
    r0: float = -1.0,
) -> float:
    """TACO-RL's form: delta = |x_c| - rho*|x|; reward passes through
    unchanged if -L <= delta < L, else replaced with the negative constant r0.
    """
    delta = compressed_len - rho * original_len
    if -tolerance <= delta < tolerance:
        return reward
    return r0


def lagrangian_penalty(
    reward: float,
    compressed_len: int,
    original_len: int,
    rho: float,
    lam: float,
) -> float:
    """Smoother alternative: r = M(...) - lambda * max(0, |x_c|/|x| - rho).
    Only penalizes exceeding the budget, not undershooting it (undershooting
    means MORE compression than requested, not a violation).
    """
    if original_len == 0:
        return reward
    over_budget = max(0.0, compressed_len / original_len - rho)
    return reward - lam * over_budget


def compression_ratio(original_len: int, compressed_len: int) -> float:
    return original_len / max(1, compressed_len)
