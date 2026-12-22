"""Naive top-k RAG baseline (DESIGN.md §13.2).

Represents the standard industry baseline we are claiming to beat on cost
and latency. Given a query and a set of candidates (which could be the 
output of a first-stage dense retriever), it re-embeds them using our shared 
backbone and selects the top-k by cosine similarity, concatenating them 
in their original order.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from compiler.encoder.backbone import Backbone


class NaiveTopKRAGBaseline:
    def __init__(self, backbone: Backbone | None = None):
        """Reuses the existing Backbone instance to avoid loading multiple 
        copies of ModernBERT into memory during eval.
        """
        self.backbone = backbone or Backbone()

    def retrieve(self, query: str, candidates: list[str], k: int) -> list[str]:
        """Returns the top-k candidates most similar to the query, 
        sorted back into their original document order.
        """
        if k >= len(candidates) or k <= 0:
            return candidates

        with torch.no_grad():
            # encode_eval handles tokenization and pooling
            q_batch = self.backbone.encode_eval([query])
            c_batch = self.backbone.encode_eval(candidates)
            
            q_emb = q_batch.pooled  # [1, d]
            c_embs = c_batch.pooled # [len(candidates), d]
            
            # cosine similarity: q_emb [1, d] unsqueezed to [1, 1, d]
            # c_embs [N, d] unsqueezed to [1, N, d]
            # Resulting sim shape: [N]
            sim = F.cosine_similarity(q_emb, c_embs, dim=-1)
            
            # Select top-k indices
            top_k_indices = torch.topk(sim, k).indices.tolist()
            
            # Sort to preserve original narrative order (standard RAG practice)
            top_k_indices.sort()
            
            return [candidates[i] for i in top_k_indices]

    def compress(self, query: str, candidates: list[str], rate: float = 0.5) -> str:
        """Helper to match LLMLingua2Baseline's interface for direct comparison.
        Selects k = ceil(len(candidates) * rate).
        """
        import math
        k = max(1, math.ceil(len(candidates) * rate))
        selected = self.retrieve(query, candidates, k)
        return " ".join(selected)
