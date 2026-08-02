"""Core IR and backend/reward contracts (DESIGN.md §12.1).

CompiledIR is the compiler's intermediate representation: everything a
backend needs to emit output, and nothing backend-specific. Keep it that
way — Phase 2 (KV backend) becomes a head swap only if no KV-only or
text-only field leaks in here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass
class RoutingAction:
    skip: bool
    corpora: list[str]
    k: int
    tool: str | None


@dataclass
class CompiledIR:
    latent: object  # Tensor [d], shared trunk output
    routing_action: RoutingAction
    retention_logits: object  # Tensor [N]
    code_indices: list[int]  # length M
    kept_span_ids: list[int]


@dataclass
class CompileStats:
    tokens_in: int
    tokens_out: int
    retrieval_calls_issued: int
    retrieval_calls_skipped: int
    compiler_latency_ms: float
    achieved_retention: float
    requested_retention: float


@dataclass
class BackendOutput:
    payload: object  # str for text backend; dict[int, tuple[Tensor, Tensor]] for KV backend


@runtime_checkable
class Backend(Protocol):
    def emit(self, ir: CompiledIR, x: list[str]) -> BackendOutput:
        """Render the IR (+ retained candidate spans) into backend-specific output."""
        ...


@runtime_checkable
class Reward(Protocol):
    def __call__(self, compiled: str, accepted: str, stats: CompileStats) -> float:
        """Acceptance-weighted, cost-aware reward (DESIGN.md §6.5). stats carries cost terms."""
        ...
