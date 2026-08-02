"""Counterfactual routing necessity labels (DESIGN.md §7.2, S2').

Derive `retrieval_was_necessary` by counterfactual: generate an answer with
candidates and without, score both against `accepted`. If the no-retrieval
answer scores within tolerance, retrieval was unnecessary — a positive
`skip` label.

[R-19]: this construction has no precedent and two known risks — (a) the
surrogate's no-retrieval ability differs from the real target model's, so
labels may not transfer; (b) label imbalance, since if retrieval is almost
always necessary the skip class starves. `measure_skip_base_rate` exists
specifically so callers check risk (b) BEFORE training (§14 M2 gate: "If
skip-positives are under ~5%, the routing head cannot be trained on that
dataset").
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from compiler.data.triples import Triple

GenerateFn = Callable[[str, list[str] | None], str]  # (query, candidates_or_None) -> answer
ScoreFn = Callable[[str, str], float]  # (answer, accepted) -> similarity in [0, 1]


@dataclass
class CounterfactualLabel:
    triple_id: str
    retrieval_was_necessary: bool
    with_candidates_score: float
    without_candidates_score: float


def label_triple(
    triple: Triple,
    generate_fn: GenerateFn,
    score_fn: ScoreFn,
    tolerance: float = 0.1,
) -> CounterfactualLabel:
    """Generate with and without candidates, score both, and derive the
    necessity label. `tolerance` is the margin within which the no-retrieval
    answer is considered "as good" — if without_score >= with_score - tolerance,
    retrieval was not necessary.
    """
    with_answer = generate_fn(triple.query, triple.candidates)
    without_answer = generate_fn(triple.query, None)

    with_score = score_fn(with_answer, triple.accepted)
    without_score = score_fn(without_answer, triple.accepted)

    necessary = without_score < with_score - tolerance
    return CounterfactualLabel(
        triple_id=triple.id,
        retrieval_was_necessary=necessary,
        with_candidates_score=with_score,
        without_candidates_score=without_score,
    )


def label_dataset(
    triples: list[Triple],
    generate_fn: GenerateFn,
    score_fn: ScoreFn,
    tolerance: float = 0.1,
) -> list[CounterfactualLabel]:
    return [label_triple(t, generate_fn, score_fn, tolerance) for t in triples]


def measure_skip_base_rate(labels: list[CounterfactualLabel]) -> float:
    """§14 M2 gate: measure the skip-positive base rate BEFORE training.
    If this is under ~0.05, the routing head cannot be trained on this
    dataset — different data is needed, not more training.
    """
    if not labels:
        return 0.0
    n_skip = sum(1 for l in labels if not l.retrieval_was_necessary)
    return n_skip / len(labels)
