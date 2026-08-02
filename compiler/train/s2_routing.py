"""S2: supervised routing head training (DESIGN.md §8, stage S2).

Gate (§14 M2): "beats always-retrieve on cost at matched quality." Trains
the flat routing head (encoder/routing.py) via cross-entropy against a
target action index derived from each triple's `routing_observed` field —
either counterfactual labels (teacher_routing.py) or, for benchmark data
that already carries ground-truth routing (synthetic, or real production
logs), the observed corpora/k/tool directly.

Per M2's gate: call `measure_skip_base_rate` on the label set BEFORE
training and refuse to proceed below the 5% threshold — training through
that condition wastes compute on a dataset that structurally cannot teach
skipping, per [R-19].
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.optim import AdamW

from compiler.data.teacher_routing import CounterfactualLabel, measure_skip_base_rate
from compiler.data.triples import Triple
from compiler.encoder.backbone import Backbone
from compiler.encoder.routing import RoutingActionSpec, RoutingHead

MIN_SKIP_BASE_RATE = 0.05


class InsufficientSkipSignal(Exception):
    """Raised when the skip base rate is below MIN_SKIP_BASE_RATE (§14 M2
    gate) — training would waste compute on a dataset that structurally
    cannot teach the routing head to skip.
    """


def _match_action_index(spec_target: RoutingActionSpec, action_space: list[RoutingActionSpec]) -> int:
    """Nearest match by corpus-set overlap, then k, then tool — exact match
    if present, else the closest non-skip action, matching the intent of
    `routing_observed` (what was actually used) rather than a synthetic
    ideal that may not exist in a bounded action space.
    """
    if spec_target.skip:
        for i, spec in enumerate(action_space):
            if spec.skip:
                return i
    best_idx, best_score = 0, -1.0
    target_corpora = set(spec_target.corpora)
    for i, spec in enumerate(action_space):
        if spec.skip:
            continue
        overlap = len(target_corpora & set(spec.corpora))
        k_match = 1.0 if spec.k == spec_target.k else 0.0
        tool_match = 1.0 if spec.tool == spec_target.tool else 0.0
        score = overlap * 10 + k_match * 2 + tool_match
        if score > best_score:
            best_score, best_idx = score, i
    return best_idx


def triple_to_target_index(triple: Triple, action_space: list[RoutingActionSpec]) -> int:
    obs = triple.routing_observed
    necessary = obs.retrieval_was_necessary if obs.retrieval_was_necessary is not None else True
    spec = RoutingActionSpec(
        skip=not necessary,
        corpora=tuple(obs.corpora_hit),
        k=obs.k_used,
        tool=obs.tool or None,
    )
    return _match_action_index(spec, action_space)


def measure_skip_base_rate_from_triples(triples: list[Triple]) -> float:
    labels = [
        CounterfactualLabel(
            triple_id=t.id,
            retrieval_was_necessary=(
                t.routing_observed.retrieval_was_necessary
                if t.routing_observed.retrieval_was_necessary is not None
                else True
            ),
            with_candidates_score=0.0,
            without_candidates_score=0.0,
        )
        for t in triples
    ]
    return measure_skip_base_rate(labels)


@dataclass
class S2Config:
    lr: float = 2e-5
    epochs: int = 3
    batch_size: int = 8
    enforce_gate: bool = True


class S2Trainer:
    def __init__(self, backbone: Backbone, routing: RoutingHead, config: S2Config):
        self.backbone = backbone
        self.routing = routing
        self.config = config
        for p in self.backbone.model.parameters():
            p.requires_grad_(False)  # staged unfreezing per [R-18] — backbone frozen at S2
        self.optimizer = AdamW(self.routing.parameters(), lr=config.lr)

    def fit(self, triples: list[Triple]) -> list[float]:
        if self.config.enforce_gate:
            rate = measure_skip_base_rate_from_triples(triples)
            if rate < MIN_SKIP_BASE_RATE:
                raise InsufficientSkipSignal(
                    f"skip base rate {rate:.3f} is below the {MIN_SKIP_BASE_RATE} threshold "
                    "(DESIGN.md §14 M2 gate) — this dataset structurally cannot teach the "
                    "routing head to skip retrieval. Get different data before proceeding, "
                    "per [R-19]."
                )

        targets = [triple_to_target_index(t, self.routing.action_space) for t in triples]
        descriptors = [f"{t.query} [user:{t.user_id or 'anon'}] [role:{t.role_id or 'default'}]" for t in triples]

        losses = []
        n = len(triples)
        bs = self.config.batch_size
        for _epoch in range(self.config.epochs):
            for i in range(0, n, bs):
                batch_desc = descriptors[i : i + bs]
                batch_targets = torch.tensor(targets[i : i + bs], dtype=torch.long)

                encoded = self.backbone.forward(batch_desc)
                logits = self.routing.logits(encoded.pooled)
                loss = torch.nn.functional.cross_entropy(logits, batch_targets)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                losses.append(float(loss.item()))
        return losses
