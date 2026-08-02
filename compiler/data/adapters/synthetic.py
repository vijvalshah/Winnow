"""Synthetic triple generator for smoke-testing the pipeline before real
benchmark adapters (LoCoMo, LongMemEval, MeetingBank) are wired in.

Not a data source for real training runs — see DESIGN.md §7.3 and [R-10].
This exists purely so every downstream module (encoder, retention head,
routing head, reward, eval harness) has something deterministic to run
against during development, without requiring network access or a real
benchmark license.

v2: the original version only asked general-programming-knowledge questions
(what does `grep` do, etc.). Running real counterfactual labeling against
them (scripts/real_routing_labels_judge.py) showed a real LLM already knows
every answer regardless of context — measured skip rate 1.00, not the
assumed 0.85. That's fatal for routing supervision in EITHER direction: a
dataset where retrieval is (almost) never necessary can't teach "when to
retrieve" any better than one where it's always necessary can teach "when
to skip" ([R-19]'s M2 gate, mirrored). Fixed by adding a second query type
built from invented facts (a fictional team's fictional password, a made-up
project's made-up launch date) that structurally CANNOT be known without
the candidate — this makes `retrieval_was_necessary` a real, verifiable
label instead of an arbitrary probability, for both classes.
"""

from __future__ import annotations

import random

from compiler.data.triples import RoutingObserved, Triple, TripleMeta

_GENERAL_KNOWLEDGE_TOPICS = [
    ("Python", "print", "output text to the console"),
    ("SQL", "JOIN", "combine rows from two or more tables"),
    ("Git", "rebase", "reapply commits on top of another base tip"),
    ("Docker", "volume", "persist data outside a container's filesystem"),
    ("Linux", "grep", "search text using patterns"),
]

# Fictional facts, invented per-generation so no LLM's training data could
# contain them — retrieval is STRUCTURALLY necessary for these, not just
# assumed to be.
_PRIVATE_FACT_TEMPLATES = [
    ("team {name}'s onboarding wifi password", "harbor-{n}-quartz-{n2}"),
    ("Project {name}'s internal launch date", "March {n}, 2027"),
    ("the {name} team's on-call escalation code", "code-violet-{n}{n2}"),
    ("the budget approved for the {name} initiative", "${n}{n2},000"),
]

_FICTIONAL_NAMES = ["Meridian", "Kestrel", "Northwind", "Coral", "Halcyon", "Ferrous", "Obsidian"]

_FILLER = (
    "Unrelated background context that should be discarded by the retention "
    "head because it does not help answer the query. "
)


def _make_candidates(load_bearing: str, rng: random.Random) -> list[str]:
    noise = [
        _FILLER + f"Filler span #{i} about {rng.choice(_GENERAL_KNOWLEDGE_TOPICS)[0]}." for i in range(4)
    ]
    spans = noise[:2] + [load_bearing] + noise[2:]
    rng.shuffle(spans)
    return spans


def _general_knowledge_triple(idx: int, rng: random.Random) -> Triple:
    topic, keyword, defn = rng.choice(_GENERAL_KNOWLEDGE_TOPICS)
    query = f"What does {keyword} do in {topic}?"
    load_bearing = f"{keyword} in {topic} is used to {defn}."
    accepted = f"{keyword} is used to {defn}."
    return Triple(
        id=f"synthetic-{idx:04d}",
        query=query,
        candidates=_make_candidates(load_bearing, rng),
        accepted=accepted,
        source="synthetic",
        user_id=f"user-{idx % 5}",
        role_id="default",
        routing_observed=RoutingObserved(
            corpora_hit=["synthetic"],
            k_used=5,
            tool="synthetic",
            retrieval_was_necessary=False,  # structurally: any competent LLM already knows this
        ),
        meta=TripleMeta(),
    )


def _private_fact_triple(idx: int, rng: random.Random) -> Triple:
    subject_template, value_template = rng.choice(_PRIVATE_FACT_TEMPLATES)
    name = rng.choice(_FICTIONAL_NAMES)
    n, n2 = rng.randint(10, 99), rng.randint(10, 99)
    subject = subject_template.format(name=name)
    value = value_template.format(name=name, n=n, n2=n2)

    query = f"What is {subject}?"
    load_bearing = f"According to internal records, {subject} is {value}."
    accepted = value

    return Triple(
        id=f"synthetic-{idx:04d}",
        query=query,
        candidates=_make_candidates(load_bearing, rng),
        accepted=accepted,
        source="synthetic",
        user_id=f"user-{idx % 5}",
        role_id="default",
        routing_observed=RoutingObserved(
            corpora_hit=["synthetic"],
            k_used=5,
            tool="synthetic",
            retrieval_was_necessary=True,  # structurally: invented per-run, no LLM could know this
        ),
        meta=TripleMeta(),
    )


def generate(n: int = 50, seed: int = 0, private_fact_ratio: float = 0.5) -> list[Triple]:
    """private_fact_ratio controls the mix of structurally-necessary
    (private fact) vs. structurally-unnecessary (general knowledge) queries.
    Default 0.5 gives a genuinely learnable, non-degenerate routing signal —
    see the module docstring for why 0.15 (the original default) collapsed
    to a measured 1.00 real skip rate.
    """
    rng = random.Random(seed)
    triples: list[Triple] = []
    for i in range(n):
        if rng.random() < private_fact_ratio:
            triples.append(_private_fact_triple(i, rng))
        else:
            triples.append(_general_knowledge_triple(i, rng))
    return triples
