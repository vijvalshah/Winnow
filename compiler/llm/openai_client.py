"""Generation model wiring — the piece STATUS.md flagged as the single
largest gap between "the RL machinery works" and "it produces a better
agent." Uses OpenAI as the frozen target/surrogate LLM per the user's
explicit choice (DESIGN.md's default assumption was Claude; this project
uses OpenAI instead — everything downstream is provider-agnostic via the
GenerateFn/ScoreFn protocols already defined in teacher_routing.py and
eval/harness.py, so this is a drop-in).

Reads OPENAI_API_KEY from the environment (.env file, gitignored — never
hardcode a key in source). Default model is gpt-4o-mini: cheap enough for
dev-scale label generation and harness runs; swap `model` for anything
sharper once real training budget is being spent, not before.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()  # picks up .env in the working directory if present

DEFAULT_MODEL = "gpt-4o-mini"


def _build_client():
    from openai import OpenAI

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY not set — expected it in the environment or a .env file "
            "in the project root (gitignored). Never hardcode it in source."
        )
    return OpenAI(api_key=api_key)

WITH_CANDIDATES_PROMPT = """Answer the question using ONLY the context below. Be concise.

Context:
{context}

Question: {query}

Answer:"""

WITHOUT_CANDIDATES_PROMPT = """Answer the question concisely from your own knowledge \
(no additional context is provided).

Question: {query}

Answer:"""


@dataclass
class OpenAIGenerator:
    model: str = DEFAULT_MODEL
    max_tokens: int = 300
    _client: object = None

    def __post_init__(self) -> None:
        self._client = _build_client()

    def __call__(self, query: str, candidates: list[str] | None) -> str:
        """Matches teacher_routing.GenerateFn's (query, candidates_or_None) -> answer
        signature directly — this IS a GenerateFn, usable anywhere one is expected.
        """
        if candidates:
            prompt = WITH_CANDIDATES_PROMPT.format(context="\n".join(candidates), query=query)
        else:
            prompt = WITHOUT_CANDIDATES_PROMPT.format(query=query)

        response = self._client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.choices[0].message.content or ""

    def generate_from_prompt(self, prompt: str) -> str:
        """Raw prompt-in, text-out — for eval.harness's `generate_fn`, which
        passes an already-compiled prompt string rather than (query, candidates).
        """
        response = self._client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.choices[0].message.content or ""


JUDGE_PROMPT = """You are grading whether a candidate answer is factually \
consistent with a reference answer. Score from 0 to 10:
  0  = contradicts the reference or is completely unrelated
  5  = partially correct, or correct but missing key information from the reference
  10 = fully consistent with the reference's factual content (wording may differ)

Do not reward the candidate for reusing the reference's exact wording — score
factual consistency, not phrasing similarity.

Reference answer: {reference}

Candidate answer: {candidate}

Respond with ONLY the integer score, nothing else."""


@dataclass
class OpenAIJudge:
    """LLM-as-judge metric ([R-5] candidate) — scores factual consistency
    rather than text overlap (token_f1) or raw embedding distance
    (embedding_cosine), which STATUS.md's real_routing_labels* scripts
    showed disagree wildly (skip rate 0.00 vs 0.80 on identical data).
    Matches the `(prediction, reference) -> float in [0,1]` metric_fn shape
    used throughout reward/metrics.py and reward/acceptance.py.
    """

    model: str = DEFAULT_MODEL
    max_tokens: int = 10
    _client: object = None

    def __post_init__(self) -> None:
        self._client = _build_client()

    def __call__(self, candidate: str, reference: str) -> float:
        prompt = JUDGE_PROMPT.format(reference=reference, candidate=candidate)
        response = self._client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        text = (response.choices[0].message.content or "").strip()
        match = re.search(r"-?\d+", text)
        if match is None:
            raise ValueError(f"OpenAIJudge could not parse a score from model output: {text!r}")
        score = max(0, min(10, int(match.group())))
        return score / 10.0
