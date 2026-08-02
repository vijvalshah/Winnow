"""Cost-aware acceptance reward (DESIGN.md §6.5) — concrete `Reward`
implementation (compiler/interfaces.py's protocol) composing:

    r = M(y_comp, y_acc) - lambda_tok*(tokens_in+tokens_out)
                         - lambda_ret*(retrieval_calls)
                         - lambda_lat*(latency)

M is pluggable ([R-5] — ablate explicitly, this is a research question not
a detail); lambda_* are derived from real prices (reward/cost.py, [R-24]),
not hand-tuned.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from compiler.interfaces import CompileStats
from compiler.reward.cost import CostWeights


@dataclass
class AcceptanceReward:
    metric_fn: Callable[[str, str], float]
    weights: CostWeights | None = None

    def __post_init__(self) -> None:
        if self.weights is None:
            self.weights = CostWeights.derived()

    def __call__(self, compiled: str, accepted: str, stats: CompileStats) -> float:
        metric = self.metric_fn(compiled, accepted)
        cost_penalty = (
            self.weights.lambda_tok * (stats.tokens_in + stats.tokens_out)
            + self.weights.lambda_ret * stats.retrieval_calls_issued
            + self.weights.lambda_lat * (stats.compiler_latency_ms / 1000.0)
        )
        return metric - cost_penalty
