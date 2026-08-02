"""Shared bidirectional encoder trunk (DESIGN.md §5.2).

ModernBERT-base by default (~150M params) — both TACO-RL and LLMLingua-2
validate encoder-classifier compression at this scale. Swap `model_name`
for `microsoft/deberta-v3-base` if ModernBERT underperforms on M3's gate.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from transformers import AutoModel, AutoTokenizer

DEFAULT_MODEL_NAME = "answerdotai/ModernBERT-base"


@dataclass
class EncodedBatch:
    hidden_states: Tensor  # [B, T, H]
    attention_mask: Tensor  # [B, T]
    pooled: Tensor  # [B, H] — mean-pooled over real (non-pad) tokens
    offsets: list[list[tuple[int, int]]]  # per-example char offsets, for span mapping


class Backbone(nn.Module):
    """Wraps a HF bidirectional encoder. One instance, shared by the routing
    head (PASS 1, query+user only) and the retention head (PASS 2, query+candidates)
    per §5.3 — trunk-sharing is [R-15], unresolved; this module doesn't presume
    an answer, it just exposes one forward() either call site can use.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME, device: str | None = None):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.hidden_size: int = self.model.config.hidden_size
        self.device = device or (
            "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model.to(self.device)

    def forward(self, texts: list[str], max_length: int = 512) -> EncodedBatch:
        enc = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
            return_offsets_mapping=True,
        )
        offsets = enc.pop("offset_mapping").tolist()
        enc = {k: v.to(self.device) for k, v in enc.items()}
        out = self.model(**enc)
        hidden = out.last_hidden_state  # [B, T, H]
        mask = enc["attention_mask"].unsqueeze(-1).float()  # [B, T, 1]
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        return EncodedBatch(
            hidden_states=hidden,
            attention_mask=enc["attention_mask"],
            pooled=pooled,
            offsets=[[(int(a), int(b)) for a, b in ex] for ex in offsets],
        )

    @torch.no_grad()
    def encode_eval(self, texts: list[str], max_length: int = 512) -> EncodedBatch:
        self.model.eval()
        return self.forward(texts, max_length=max_length)
