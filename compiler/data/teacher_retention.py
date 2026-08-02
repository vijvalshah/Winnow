"""Retention teacher labels (DESIGN.md §7.2, S1).

Real version calls a strong model (Claude) offline to mark which candidate
spans were load-bearing for `accepted`, mirroring LLMLingua-2's GPT-4
distillation. That needs an API key and network access this module doesn't
assume. Two label sources are provided:

  - `heuristic_labels`: a zero-dependency stand-in for development/smoke
    testing — marks a token "keep" if it appears (as a normalized token) in
    `accepted`. This is NOT the real teacher and will not produce
    LLMLingua-2-quality supervision; it exists so S1Trainer has real labels
    to train against before Claude-based labeling is wired in.
  - `claude_labels`: the real path, calls Claude via the `anthropic` SDK to
    mark load-bearing spans. Requires ANTHROPIC_API_KEY.

[R-9]: teacher label quality is an unmeasured dependency. Before trusting
either path for real training, validate on 100-200 hand-checked examples by
ablating marked vs. unmarked spans and measuring answer degradation.
"""

from __future__ import annotations

import json
import re

from compiler.data.triples import Triple


def _normalize_token(tok: str) -> str:
    return re.sub(r"[^a-z0-9]", "", tok.lower())


def _parse_json_array(text: str) -> list:
    """Chat models routinely wrap JSON in ```json ... ``` fences even when
    told not to — strip them before parsing rather than letting a real
    label-generation call fail on formatting. Found live: gpt-4o-mini
    returned '```json\\n[1, 1]\\n```' for this exact prompt.
    """
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[a-zA-Z]*\n?", "", stripped)
        stripped = re.sub(r"\n?```$", "", stripped)
    return json.loads(stripped)


def heuristic_labels(text: str, accepted: str, offsets: list[tuple[int, int]]) -> list[int]:
    """Per-token keep(1)/drop(0) label: keep tokens whose normalized text
    appears in the normalized accepted-answer token set. Placeholder teacher
    — see module docstring.
    """
    accepted_tokens = {_normalize_token(t) for t in accepted.split()}
    accepted_tokens.discard("")
    labels: list[int] = []
    for start, end in offsets:
        if start == end:  # special token (CLS/SEP/pad), never retained
            labels.append(0)
            continue
        tok_text = _normalize_token(text[start:end])
        labels.append(1 if tok_text and tok_text in accepted_tokens else 0)
    return labels


CLAUDE_LABEL_PROMPT = """You are labeling which spans of retrieved context were \
load-bearing for producing the accepted answer below. Mark each candidate span \
as "keep" (the answer could not have been produced without it) or "drop" \
(irrelevant to the answer).

Query: {query}

Candidate spans (indexed):
{spans}

Accepted answer: {accepted}

Respond with a JSON array of 0/1 integers, one per candidate span, in order. \
Output nothing else."""


def build_claude_prompt(triple: Triple) -> str:
    spans = "\n".join(f"[{i}] {c}" for i, c in enumerate(triple.candidates))
    return CLAUDE_LABEL_PROMPT.format(query=triple.query, spans=spans, accepted=triple.accepted)


def claude_labels(triple: Triple, client=None, model: str = "claude-opus-5") -> list[int]:
    """Real teacher path. `client` is an anthropic.Anthropic() instance —
    injected rather than constructed here so callers control credentials
    and this module stays importable without the anthropic package or a key.
    """
    if client is None:
        import anthropic  # local import: optional dependency

        client = anthropic.Anthropic()

    prompt = build_claude_prompt(triple)
    response = client.messages.create(
        model=model,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )
    text = next(b.text for b in response.content if b.type == "text")
    span_labels = _parse_json_array(text)
    if len(span_labels) != len(triple.candidates):
        raise ValueError(
            f"Claude returned {len(span_labels)} labels for {len(triple.candidates)} candidates "
            f"(triple {triple.id}) — prompt/response mismatch, do not silently truncate."
        )
    return span_labels


def openai_labels(triple: Triple, client=None, model: str = "gpt-4o-mini") -> list[int]:
    """Real teacher path used by this project (OpenAI, not Claude — see
    compiler/llm/openai_client.py for why). Same prompt/response contract
    as claude_labels: a JSON array of one 0/1 per candidate span.
    """
    if client is None:
        from compiler.llm.openai_client import _build_client

        client = _build_client()

    prompt = build_claude_prompt(triple)
    response = client.chat.completions.create(
        model=model,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )
    text = response.choices[0].message.content or ""
    span_labels = _parse_json_array(text)
    if len(span_labels) != len(triple.candidates):
        raise ValueError(
            f"OpenAI returned {len(span_labels)} labels for {len(triple.candidates)} candidates "
            f"(triple {triple.id}) — prompt/response mismatch, do not silently truncate."
        )
    return span_labels


def span_labels_to_token_labels(
    span_labels: list[int], candidates: list[str], full_text: str, offsets: list[tuple[int, int]]
) -> list[int]:
    """Expand span-level keep/drop labels to per-token labels by locating each
    candidate span's character range inside `full_text` (assumes candidates
    were concatenated in order to build full_text, which is this project's
    convention for encoder input — see teacher_retention tests).
    """
    span_ranges: list[tuple[int, int, int]] = []  # (start_char, end_char, label)
    cursor = 0
    for cand, label in zip(candidates, span_labels):
        start = full_text.index(cand, cursor)
        end = start + len(cand)
        span_ranges.append((start, end, label))
        cursor = end

    token_labels: list[int] = []
    for tok_start, tok_end in offsets:
        if tok_start == tok_end:
            token_labels.append(0)
            continue
        label = 0
        for start, end, span_label in span_ranges:
            if tok_start >= start and tok_end <= end:
                label = span_label
                break
        token_labels.append(label)
    return token_labels
