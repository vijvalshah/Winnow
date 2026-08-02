"""Candidate M(y_comp, y_ref) implementations (DESIGN.md §6.5, [R-5]).

Choice of M is a research problem, not a detail — each has a distinct
reward-hacking surface (§18, referenced but not received in full — see
DESIGN.md's truncation note). Ablate explicitly (§13.5 item 8); do not
pick one and assume it's right.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Callable, Protocol


def _normalize(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return text.split()


def exact_match(y_comp: str, y_ref: str) -> float:
    return 1.0 if _normalize(y_comp) == _normalize(y_ref) else 0.0


def token_f1(y_comp: str, y_ref: str) -> float:
    """Unigram F1 over normalized tokens — the SQuAD-style metric. Cheap,
    no model dependency, good default for [R-5]'s ablation baseline.
    """
    pred = _normalize(y_comp)
    ref = _normalize(y_ref)
    if not pred and not ref:
        return 1.0
    if not pred or not ref:
        return 0.0
    common = Counter(pred) & Counter(ref)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred)
    recall = num_same / len(ref)
    return 2 * precision * recall / (precision + recall)


class EmbedFn(Protocol):
    def __call__(self, texts: list[str]) -> list[list[float]]: ...


def embedding_cosine(embed_fn: EmbedFn) -> Callable[[str, str], float]:
    """Factory: bind an embedding function (e.g. Backbone.encode_eval(...).pooled)
    without this module depending on any specific encoder implementation.
    """

    def metric(y_comp: str, y_ref: str) -> float:
        vecs = embed_fn([y_comp, y_ref])
        a, b = vecs[0], vecs[1]
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        if na == 0 or nb == 0:
            return 0.0
        return dot / (na * nb)

    return metric


REGISTRY: dict[str, Callable[[str, str], float]] = {
    "exact_match": exact_match,
    "token_f1": token_f1,
}
