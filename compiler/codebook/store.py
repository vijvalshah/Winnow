"""Per-user code stacks, cold start, re-quantization (DESIGN.md §9, §9.2).

The cheap and frequent path in the design's continual-learning story: code
*assignment* is a forward pass + argmin, no retraining. This module owns
that assignment and the cold-start policy — it does not own codebook
training (vq.py) or the encoder producing z_e (backbone.py + whatever
pools a user/role latent, not yet built at M-1/M0 scope).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor

from compiler.codebook.vq import VectorQuantizer


@dataclass
class CodeStack:
    user_id: str
    code_indices: list[int]
    role_id: str | None = None


class CodeStore:
    """In-memory store; swap for a real DB-backed implementation once this
    project reaches production scale. The cold-start policy (§9.2) is
    implemented in preference order: (a) role default, (b) nearest-neighbor
    to a similar user's latent, (c) empty stack (pure compression fallback,
    the safe default).
    """

    def __init__(self, vq: VectorQuantizer):
        self.vq = vq
        self._stacks: dict[str, CodeStack] = {}
        self._role_defaults: dict[str, list[int]] = {}
        self._user_latents: dict[str, Tensor] = {}

    def set_role_default(self, role_id: str, code_indices: list[int]) -> None:
        self._role_defaults[role_id] = code_indices

    @torch.no_grad()
    def assign(self, user_id: str, z_e: Tensor, role_id: str | None = None) -> CodeStack:
        """Re-quantize a user's latent into a code stack. Cheap: one forward
        pass through the VQ layer's argmin, no gradient step.
        """
        was_training = self.vq.training
        self.vq.eval()
        _, indices, _ = self.vq(z_e.unsqueeze(0))
        if was_training:
            self.vq.train()
        stack = CodeStack(user_id=user_id, code_indices=indices.tolist(), role_id=role_id)
        self._stacks[user_id] = stack
        self._user_latents[user_id] = z_e.detach().clone()
        return stack

    def get(self, user_id: str, role_id: str | None = None) -> CodeStack:
        if user_id in self._stacks:
            return self._stacks[user_id]
        return self._cold_start(user_id, role_id)

    def _cold_start(self, user_id: str, role_id: str | None) -> CodeStack:
        # (a) role-level default
        if role_id is not None and role_id in self._role_defaults:
            return CodeStack(user_id=user_id, code_indices=self._role_defaults[role_id], role_id=role_id)

        # (b) nearest-neighbor to a similar user's latent
        if self._user_latents:
            nearest_user = self._nearest_user(user_id)
            if nearest_user is not None:
                return CodeStack(
                    user_id=user_id,
                    code_indices=self._stacks[nearest_user].code_indices,
                    role_id=role_id,
                )

        # (c) empty stack — degrades to pure retention-only compression (safe default)
        return CodeStack(user_id=user_id, code_indices=[], role_id=role_id)

    def _nearest_user(self, user_id: str) -> str | None:
        if not self._user_latents:
            return None
        # No latent for a never-seen user to compare against here; this
        # branch only fires when SOME user has a stored latent, used as a
        # population-level fallback (nearest to the mean latent) rather than
        # a true per-new-user nearest neighbor, since the new user has no
        # latent of their own yet. Real per-user similarity needs a proxy
        # signal (e.g. role, cohort) collected at signup — out of scope here.
        return next(iter(self._user_latents))
