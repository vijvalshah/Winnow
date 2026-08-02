"""Eval harness (DESIGN.md §13, §13.6).

Logs, per run: task metric, prompt/completion tokens separately, retrieval
calls issued, compiler latency, end-to-end cost, achieved vs requested
compression. Codebook usage histogram/perplexity and per-head gradient
norms are logged by the training loops that own those components, not here.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

from compiler.reward.cost import query_cost


@dataclass
class RunRecord:
    example_id: str
    task_metric: float
    tokens_in_prompt: int
    tokens_in_completion: int
    retrieval_calls_issued: int
    retrieval_calls_skipped: int
    compiler_latency_ms: float
    requested_retention: float
    achieved_retention: float
    cost_usd: float


@dataclass
class HarnessResult:
    records: list[RunRecord] = field(default_factory=list)

    def add(self, record: RunRecord) -> None:
        self.records.append(record)

    def summary(self) -> dict[str, float]:
        if not self.records:
            return {}
        n = len(self.records)
        return {
            "n": n,
            "mean_task_metric": sum(r.task_metric for r in self.records) / n,
            "mean_tokens_in_prompt": sum(r.tokens_in_prompt for r in self.records) / n,
            "mean_tokens_in_completion": sum(r.tokens_in_completion for r in self.records) / n,
            "mean_compiler_latency_ms": sum(r.compiler_latency_ms for r in self.records) / n,
            "mean_achieved_retention": sum(r.achieved_retention for r in self.records) / n,
            "mean_cost_usd": sum(r.cost_usd for r in self.records) / n,
            "total_retrieval_calls_issued": sum(r.retrieval_calls_issued for r in self.records),
            "total_retrieval_calls_skipped": sum(r.retrieval_calls_skipped for r in self.records),
            "retrieval_skip_rate": sum(r.retrieval_calls_skipped for r in self.records)
            / max(
                1,
                sum(r.retrieval_calls_issued for r in self.records)
                + sum(r.retrieval_calls_skipped for r in self.records),
            ),
        }


CompileFn = Callable[[str], tuple[str, dict]]  # query -> (compiled_prompt, stats_dict)
ScoreFn = Callable[[str, str], float]  # (compiled_output, accepted) -> task metric


def run_harness(
    examples: list[tuple[str, str, str]],  # (id, query, accepted)
    compile_fn: CompileFn,
    generate_fn: Callable[[str], str],  # compiled_prompt -> model output (frozen target LLM)
    score_fn: ScoreFn,
    requested_retention: float,
) -> HarnessResult:
    result = HarnessResult()
    for example_id, query, accepted in examples:
        t0 = time.perf_counter()
        compiled_prompt, stats = compile_fn(query)
        latency_ms = (time.perf_counter() - t0) * 1000

        output = generate_fn(compiled_prompt)
        metric = score_fn(output, accepted)

        tokens_in_prompt = stats.get("tokens_in_prompt", len(compiled_prompt.split()))
        tokens_in_completion = stats.get("tokens_in_completion", len(output.split()))
        retrieval_issued = stats.get("retrieval_calls_issued", 0)
        retrieval_skipped = stats.get("retrieval_calls_skipped", 0)
        achieved_retention = stats.get("achieved_retention", 1.0)

        cost = query_cost(tokens_in_prompt, tokens_in_completion, retrieval_issued)

        result.add(
            RunRecord(
                example_id=example_id,
                task_metric=metric,
                tokens_in_prompt=tokens_in_prompt,
                tokens_in_completion=tokens_in_completion,
                retrieval_calls_issued=retrieval_issued,
                retrieval_calls_skipped=retrieval_skipped,
                compiler_latency_ms=latency_ms,
                requested_retention=requested_retention,
                achieved_retention=achieved_retention,
                cost_usd=cost,
            )
        )
    return result
