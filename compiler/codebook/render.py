"""Code-index -> text-fragment renderer (DESIGN.md §5.2, [R-3]).

Highest-variance design decision in Phase 1, no published precedent. Three
candidates, all implemented so they can be A/B'd (§13.5 item 7 — "Renderer
variants (a/b/c)"):

  (a) FixedFragmentRenderer  — one hand-authored fragment per code index,
      assigned deterministically at construction. Assignment is arbitrary
      until training gives codes real semantics; the fragment TEXT is fixed,
      but which code maps to which slot is what training (routing gradients
      into the codebook) actually determines.
  (b) PhraseBankRenderer     — nearest phrase from a bank, by cosine
      similarity between the code's embedding and pre-computed phrase
      embeddings. Falls back to a deterministic hash-based pick if no
      phrase embeddings are supplied (keeps this renderer usable before an
      embedding model is wired in for the phrase bank).
  (c) OpaqueTokenRenderer    — emits an opaque token per code (e.g.
      "<code_7>") and relies on the target model inferring meaning from
      context, extending LLMLingua's human-unreadable-but-model-
      interpretable finding — UNPROVEN for injected (not input-derived)
      tokens per [R-3]. Cheapest to implement; likely the first one to
      falsify or confirm empirically.
"""

from __future__ import annotations

import hashlib
import math
from typing import Protocol

import torch
from torch import Tensor


class Renderer(Protocol):
    def render(self, code_indices: list[int]) -> str: ...


class FixedFragmentRenderer:
    def __init__(self, num_codes: int, fragments: dict[int, str] | None = None):
        self.num_codes = num_codes
        # Default fragments are deliberately generic placeholders — real
        # fragment authoring is a downstream research task, not a code task.
        self.fragments = fragments or {i: f"[style-code-{i}]" for i in range(num_codes)}

    def render(self, code_indices: list[int]) -> str:
        return " ".join(self.fragments.get(i, f"[style-code-{i}]") for i in code_indices)


class PhraseBankRenderer:
    def __init__(self, phrase_bank: list[str], phrase_embeddings: Tensor | None = None):
        if not phrase_bank:
            raise ValueError("phrase_bank must be non-empty")
        self.phrase_bank = phrase_bank
        self.phrase_embeddings = phrase_embeddings  # [P, D] or None

    def _pick_by_hash(self, code_index: int) -> str:
        h = int(hashlib.sha256(str(code_index).encode()).hexdigest(), 16)
        return self.phrase_bank[h % len(self.phrase_bank)]

    def render_one(self, code_index: int, code_embedding: Tensor | None = None) -> str:
        if self.phrase_embeddings is None or code_embedding is None:
            return self._pick_by_hash(code_index)
        sims = torch.nn.functional.cosine_similarity(
            code_embedding.unsqueeze(0), self.phrase_embeddings, dim=1
        )
        return self.phrase_bank[int(sims.argmax().item())]

    def render(self, code_indices: list[int], code_embeddings: Tensor | None = None) -> str:
        phrases = []
        for i, idx in enumerate(code_indices):
            emb = code_embeddings[i] if code_embeddings is not None else None
            phrases.append(self.render_one(idx, emb))
        return " ".join(phrases)


class OpaqueTokenRenderer:
    def render(self, code_indices: list[int]) -> str:
        return " ".join(f"<code_{i}>" for i in code_indices)


RENDERERS: dict[str, type] = {
    "fixed_fragment": FixedFragmentRenderer,
    "phrase_bank": PhraseBankRenderer,
    "opaque_token": OpaqueTokenRenderer,
}
