"""Routing head (DESIGN.md §6.2).

a_route = (skip, corpus_subset, k, tool). [R-16] flags factored independence
as likely wrong (k should depend on corpus subset; skip=1 makes the rest
moot) but says start flat if the joint space is small (~<=200) — that
sidesteps the issue entirely. This implementation is FLAT: one softmax over
the enumerated joint action space, built from the corpora/k/tool universes
at construction time. Revisit with a factored/autoregressive head only if
`len(action_space) > ~200` for the real deployment's corpus count, per [R-16].
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import torch
from torch import Tensor, nn

from compiler.interfaces import RoutingAction


@dataclass(frozen=True)
class RoutingActionSpec:
    skip: bool
    corpora: tuple[str, ...]
    k: int
    tool: str | None


def build_action_space(
    corpora_universe: list[str],
    k_values: tuple[int, ...] = (0, 2, 4, 8, 16),
    tools: tuple[str, ...] = ("vector", "lexical", "graph"),
    max_corpora_per_action: int = 2,
) -> list[RoutingActionSpec]:
    """Enumerate the joint action space. Kept small deliberately (§6.2, [R-16]):
    only skip=True (1 action) plus non-skip actions over a bounded corpus-subset
    size, k>0, and single tool choice.
    """
    space: list[RoutingActionSpec] = [RoutingActionSpec(skip=True, corpora=(), k=0, tool=None)]
    corpus_subsets: list[tuple[str, ...]] = [(c,) for c in corpora_universe]
    if max_corpora_per_action >= 2:
        for i in range(len(corpora_universe)):
            for j in range(i + 1, len(corpora_universe)):
                corpus_subsets.append((corpora_universe[i], corpora_universe[j]))
    for subset, k, tool in product(corpus_subsets, k_values, tools):
        if k == 0:
            continue
        space.append(RoutingActionSpec(skip=False, corpora=subset, k=k, tool=tool))
    return space


class RoutingHead(nn.Module):
    def __init__(self, hidden_size: int, action_space: list[RoutingActionSpec]):
        super().__init__()
        if len(action_space) > 200:
            raise ValueError(
                f"Flat routing action space has {len(action_space)} actions (> 200, [R-16] "
                "threshold) — switch to a factored/autoregressive head instead of flattening further."
            )
        self.action_space = action_space
        self.linear = nn.Linear(hidden_size, len(action_space))

    def logits(self, pooled: Tensor) -> Tensor:
        return self.linear(pooled)

    def sample(self, pooled: Tensor) -> tuple[list[RoutingAction], Tensor, Tensor]:
        """Returns (actions, log_probs, entropy) for REINFORCE/GRPO (§6.6)."""
        logits = self.logits(pooled)
        dist = torch.distributions.Categorical(logits=logits)
        idx = dist.sample()
        actions = [self._to_action(i.item()) for i in idx]
        return actions, dist.log_prob(idx), dist.entropy()

    def argmax(self, pooled: Tensor) -> list[RoutingAction]:
        idx = self.logits(pooled).argmax(dim=-1)
        return [self._to_action(i.item()) for i in idx]

    def _to_action(self, i: int) -> RoutingAction:
        spec = self.action_space[i]
        return RoutingAction(skip=spec.skip, corpora=list(spec.corpora), k=spec.k, tool=spec.tool)
