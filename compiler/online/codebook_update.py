"""Online codebook updates (DESIGN.md §9.1, [R-20]).

Periodic EMA update + dead-code restart on new interaction data — the VQ
layer's own `training=True` forward pass already does this (vq.py's
`_ema_update`); this module just batches new latents and drives that call
on a schedule, and exposes the pre/post usage stats [R-20] says to log.

[R-20] flags online codebook updates interacting with a frozen retention
head as untested and "the most likely source of slow production
degradation" — measure quality on a fixed held-out set after every update
this module performs (see `EvalFn` below), don't just apply the update and
move on.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor

from compiler.codebook.vq import VectorQuantizer

EvalFn = Callable[[], float]  # e.g. task metric on a fixed held-out set


@dataclass
class UpdateReport:
    n_examples: int
    perplexity_before: float
    perplexity_after: float
    held_out_metric_before: float | None
    held_out_metric_after: float | None

    def regressed(self, tolerance: float = 0.02) -> bool:
        if self.held_out_metric_before is None or self.held_out_metric_after is None:
            return False
        return self.held_out_metric_after < self.held_out_metric_before - tolerance


def apply_online_update(
    vq: VectorQuantizer,
    new_latents: Tensor,  # [N, D] latents accumulated since the last update
    eval_fn: EvalFn | None = None,
) -> UpdateReport:
    """Runs the EMA update via VQ's own training-mode forward pass, and
    measures held-out quality before/after so a caller can detect the
    degradation [R-20] warns about and roll back (this function does not
    roll back itself — that decision belongs to the caller, since "roll
    back" implies keeping a snapshot, which is a policy choice).
    """
    perplexity_before = vq.perplexity()
    held_out_before = eval_fn() if eval_fn is not None else None

    was_training = vq.training
    vq.train()
    with torch.no_grad():
        vq(new_latents)
    vq.train(was_training)

    perplexity_after = vq.perplexity()
    held_out_after = eval_fn() if eval_fn is not None else None

    return UpdateReport(
        n_examples=new_latents.shape[0],
        perplexity_before=perplexity_before,
        perplexity_after=perplexity_after,
        held_out_metric_before=held_out_before,
        held_out_metric_after=held_out_after,
    )
