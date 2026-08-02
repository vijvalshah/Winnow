"""MeetingBank adapter (DESIGN.md §7.3, item 2).

Needed to reproduce TACO-RL / LLMLingua-2 and confirm the harness is
correct before M0 can pass (§14 M0 gate). This module maps the
`lytang/MeetingBank-transcript` HF dataset into this project's Triple
schema: `query` is a fixed summarization instruction, `candidates` is the
transcript split into chunks (retention operates per-chunk), and `accepted`
is the reference summary — which stands in for a human-accepted output at
this stage, per §7.3 item 2's purpose (harness validation, not personalization).
"""

from __future__ import annotations

import re

from compiler.data.triples import RoutingObserved, Triple, TripleMeta

SUMMARIZE_INSTRUCTION = "Summarize the key decisions and discussion points from this city council meeting."


def _chunk_transcript(transcript: str, chunk_chars: int = 800) -> list[str]:
    """Split into candidate spans on sentence boundaries near chunk_chars —
    keeps chunk granularity comparable to what a real retriever would return
    (a handful of spans, not one giant block), which is what the retention
    head is meant to operate over.
    """
    sentences = re.split(r"(?<=[.!?])\s+", transcript.strip())
    chunks: list[str] = []
    current = ""
    for sent in sentences:
        if len(current) + len(sent) > chunk_chars and current:
            chunks.append(current.strip())
            current = sent
        else:
            current = f"{current} {sent}".strip()
    if current:
        chunks.append(current.strip())
    return chunks


def load(split: str = "train", limit: int | None = None) -> list[Triple]:
    """Requires the `datasets` package and network access to the HF Hub on
    first call (cached locally after). Raises with a clear message if
    `datasets` isn't installed, rather than failing on an unrelated import
    error deeper in the call stack.
    """
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise ImportError(
            "compiler.data.adapters.meetingbank requires the `datasets` package: "
            "pip install datasets"
        ) from e

    ds = load_dataset("lytang/MeetingBank-transcript", split=split)
    triples: list[Triple] = []
    for i, row in enumerate(ds):
        if limit is not None and i >= limit:
            break
        transcript = row.get("source") or row.get("transcript") or ""
        summary = row.get("reference") or row.get("summary") or row.get("target") or ""
        if not transcript or not summary:
            continue
        candidates = _chunk_transcript(transcript)
        triples.append(
            Triple(
                id=f"meetingbank-{split}-{i:05d}",
                query=SUMMARIZE_INSTRUCTION,
                candidates=candidates,
                accepted=summary.strip(),
                source="meetingbank",
                routing_observed=RoutingObserved(
                    corpora_hit=["meetingbank"],
                    k_used=len(candidates),
                    tool="none",
                    retrieval_was_necessary=True,  # single-corpus benchmark; no routing signal (§7.3 item 2 limitation)
                ),
                meta=TripleMeta(),
            )
        )
    return triples
