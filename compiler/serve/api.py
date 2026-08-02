"""compile() core (DESIGN.md §10.1, §5.3).

Two-pass inference path:
  PASS 1 (decide)  — encode(query + user/role descriptor) -> routing head -> a_route
  PASS 2 (compact) — execute retrieval per a_route -> re-encode(query + candidates)
                     -> retention head -> select top-ceil(budget*N), order-preserving
                     -> codebook lookup -> render -> emit

Trunk-sharing across passes is unresolved ([R-15]); this uses option (a) —
same trunk twice — per the doc's own default recommendation ("cheapest,
preserves the shared-IR story... measure whether joint training helps or
hurts; if (a) shows negative transfer, (b) is the fallback").
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

import torch

from compiler.codebook.render import Renderer
from compiler.codebook.store import CodeStore
from compiler.codebook.vq import VectorQuantizer
from compiler.encoder.backbone import Backbone
from compiler.encoder.retention import RetentionHead
from compiler.encoder.routing import RoutingHead
from compiler.interfaces import CompileStats, RoutingAction


class Retriever(Protocol):
    """External, frozen, dumb (§5.2) — the routing head calls it; this
    project does not improve it. Any object with this method works.
    """

    def retrieve(self, query: str, corpora: list[str], k: int, tool: str | None) -> list[str]: ...


@dataclass
class Compiled:
    prompt: str
    codes: list[int]
    routing: RoutingAction
    stats: CompileStats


class Compiler:
    def __init__(
        self,
        backbone: Backbone,
        routing_head: RoutingHead,
        retention_head: RetentionHead,
        vq: VectorQuantizer,
        code_store: CodeStore,
        renderer: Renderer,
    ):
        self.backbone = backbone
        self.routing_head = routing_head
        self.retention_head = retention_head
        self.vq = vq
        self.code_store = code_store
        self.renderer = renderer

    @torch.no_grad()
    def compile(
        self,
        query: str,
        user_id: str | None = None,
        role_id: str | None = None,
        retriever: Retriever | None = None,
        budget: float = 0.5,
    ) -> Compiled:
        # PASS 1 — decide (argmax at inference)
        pass1_text = f"{query} [user:{user_id or 'anon'}] [role:{role_id or 'default'}]"
        pass1 = self.backbone.encode_eval([pass1_text])
        routing_action = self.routing_head.argmax(pass1.pooled)[0]
        return self.compile_with_action(query, routing_action, user_id, role_id, retriever, budget)

    @torch.no_grad()
    def compile_with_action(
        self,
        query: str,
        routing_action: RoutingAction,
        user_id: str | None = None,
        role_id: str | None = None,
        retriever: Retriever | None = None,
        budget: float = 0.5,
    ) -> Compiled:
        """PASS 2 only, given an externally-decided routing action. Used
        directly by compile() (argmax action) and by the RL trainers
        (s4_rl_fidelity.py, s5_rl_acceptance.py), which sample the action
        themselves via routing_head.sample() to compute a reward per sample —
        argmax has no gradient signal to train against.
        """
        t0 = time.perf_counter()

        retrieval_issued = 0
        retrieval_skipped = 0
        candidates: list[str] = []

        # PASS 2 — compact
        if routing_action.skip:
            retrieval_skipped = 1
        else:
            if retriever is None:
                raise ValueError(
                    "routing decided to retrieve (skip=False) but no retriever was provided — "
                    "compile() will not silently fabricate candidates."
                )
            candidates = retriever.retrieve(query, routing_action.corpora, routing_action.k, routing_action.tool)
            retrieval_issued = 1

        full_text = query if not candidates else query + " " + " ".join(candidates)
        pass2 = self.backbone.encode_eval([full_text])
        n_real = int(pass2.attention_mask[0].sum().item())

        if candidates:
            kept_indices = self.retention_head.select(pass2.hidden_states, pass2.attention_mask, rho=budget)[0]
            achieved_retention = len(kept_indices) / max(1, n_real)
            offsets = pass2.offsets[0]
            kept_char_spans = [offsets[i] for i in kept_indices if offsets[i][0] != offsets[i][1]]
            retained_text = "".join(full_text[s:e] + " " for s, e in kept_char_spans).strip()
        else:
            kept_indices = []
            achieved_retention = 1.0
            retained_text = query

        # codebook lookup (per-user/role) -> render -> emit
        if user_id is not None:
            code_stack = self.code_store.get(user_id, role_id=role_id)
        else:
            code_stack = self.code_store.get("__anonymous__", role_id=role_id)
        rendered = self.renderer.render(code_stack.code_indices) if code_stack.code_indices else ""

        prompt = f"{rendered} {retained_text}".strip() if rendered else retained_text

        latency_ms = (time.perf_counter() - t0) * 1000
        stats = CompileStats(
            tokens_in=len(prompt.split()),
            tokens_out=0,  # filled in by the caller once the target LLM responds
            retrieval_calls_issued=retrieval_issued,
            retrieval_calls_skipped=retrieval_skipped,
            compiler_latency_ms=latency_ms,
            achieved_retention=achieved_retention,
            requested_retention=budget,
        )
        return Compiled(prompt=prompt, codes=code_stack.code_indices, routing=routing_action, stats=stats)
