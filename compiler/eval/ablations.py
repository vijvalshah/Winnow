"""Ablations (DESIGN.md §13.5) — "these are the results, not extras."

Of the 14 listed ablations, the ones below are implemented because the
underlying mechanism already exists and is tested. The rest are listed
explicitly with the reason they're blocked, per the "no silent caps" rule —
a missing ablation should be visible, not silently absent.

Implemented:
  2.  Codebook on/off at matched token budget           -> Hypothesis 2
  6.  K, M, RVQ depth sweep                               -> [R-4]
  7.  Renderer variants (a/b/c)                           -> [R-3]
  8.  Reward metric M variants                            -> [R-5]
  12. Per-user vs per-role code granularity
  13. Cold-start strategies                               -> §9.2
  14. Online-update stability                             -> [R-20]

Mechanically unblocked as of compiler/llm/openai_client.py (real generation
model now wired in), but NOT YET RUN — the machinery exists, the actual
comparison run producing a result does not:
  1.  Acceptance vs fidelity reward (headline, H1)        -> S4 (fidelity)
      and S5 (acceptance) trainers both exist and are individually
      correctness-tested (tests/test_s4_rl_fidelity.py, test_s5_rl_acceptance.py),
      but always against a synthetic/proxy reward. Running BOTH against the
      same real-generation reward, on enough real data to compare, hasn't
      happened — that run is the actual H1 result, and it hasn't been done.
  3.  Routing on/off (H3)                                  -> same story:
      the mechanism (compile() with routing vs an "always retrieve" stub)
      exists, scoring it on real generated output at scale does not.

Blocked (need infra not yet built — see STATUS.md "Known gaps"):
  5.  Surrogate -> Claude transfer correlation ([R-11] gate) -> this project
      uses OpenAI as the real target model (user's choice), not a
      surrogate-to-Claude setup — [R-11] as originally scoped (validate a
      cheap surrogate's reward correlates with Claude's) doesn't apply
      as-is; if Claude is ever added as a second target, re-scope this item.
  9.  Estimator per head ([R-6])                          -> needs S4/S5 run
      to convergence on real data to compare against a unified-estimator
      variant; not meaningful on synthetic smoke data.
  10. Trunk sharing across passes ([R-15])                 -> needs a second
      architecture variant (separate routing trunk) not yet built.
  11. Action-space factorization ([R-16])                  -> needs a
      factored/autoregressive routing head variant not yet built; only the
      flat head (encoder/routing.py) exists.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from torch import Tensor

from compiler.codebook.render import Renderer
from compiler.codebook.store import CodeStore
from compiler.codebook.vq import VectorQuantizer
from compiler.serve.api import Compiled, Compiler, Retriever


NOT_YET_RUN_ABLATIONS = {
    1: "Acceptance vs fidelity reward (H1, headline) — machinery exists (S4/S5 + real OpenAI generation), real comparison run not yet done",
    3: "Routing on/off (H3) — same real-generation harness as #1, real comparison run not yet done",
}

BLOCKED_ABLATIONS = {
    5: "Surrogate -> Claude transfer correlation ([R-11] gate) — project uses OpenAI as real target, not Claude surrogate; re-scope if Claude is added",
    9: "Estimator per head ([R-6]) — needs convergence on real data, not synthetic smoke data",
    10: "Trunk sharing across passes ([R-15]) — needs a second (separate-trunk) architecture variant",
    11: "Action-space factorization ([R-16]) — needs a factored/autoregressive routing head variant",
}


# --- 2. Codebook on/off at matched token budget (Hypothesis 2) -------------


@dataclass
class CodebookAblationResult:
    with_codes: list[Compiled]
    without_codes: list[Compiled]


def codebook_on_off(
    compiler: Compiler,
    queries: list[str],
    user_id: str,
    retriever: Retriever,
    budget: float,
) -> CodebookAblationResult:
    """Compares compile() output with the user's real code stack vs. with
    the code stack forced empty (pure retention-only compression — §9.2's
    "safe default"). Same retention budget both times, so any quality
    difference isolates the codebook's contribution.
    """
    real_stack = compiler.code_store.get(user_id)
    with_codes = [compiler.compile(q, user_id=user_id, retriever=retriever, budget=budget) for q in queries]

    original_indices = real_stack.code_indices
    compiler.code_store._stacks[user_id].code_indices = []
    try:
        without_codes = [compiler.compile(q, user_id=user_id, retriever=retriever, budget=budget) for q in queries]
    finally:
        compiler.code_store._stacks[user_id].code_indices = original_indices

    return CodebookAblationResult(with_codes=with_codes, without_codes=without_codes)


# --- 6. K, M, RVQ depth sweep ([R-4]) --------------------------------------


@dataclass
class CapacitySweepPoint:
    num_codes: int
    num_stages: int
    perplexity: float
    reconstruction_error: float


def capacity_sweep(
    warmup_batch: Tensor,
    num_codes_options: list[int],
    num_stages_options: list[int],
    ema_decay: float = 0.9,
) -> list[CapacitySweepPoint]:
    """Trains a fresh VQ/RVQ at each (K, M) point on the same warmup batch
    and reports perplexity + reconstruction error — the two signals [R-4]
    says to use before picking K/M ("estimate the number of distinguishable
    user/role behaviors... before picking values").
    """
    from compiler.codebook.rvq import ResidualVQ

    results = []
    code_dim = warmup_batch.shape[1]
    for num_codes in num_codes_options:
        for num_stages in num_stages_options:
            if num_stages == 1:
                vq = VectorQuantizer(num_codes=num_codes, code_dim=code_dim, ema_decay=ema_decay)
                vq.kmeans_init(warmup_batch)
                vq.train()
                z_q, _, _ = vq(warmup_batch)
                perplexity = vq.perplexity()
            else:
                rvq = ResidualVQ(num_stages=num_stages, num_codes=num_codes, code_dim=code_dim, ema_decay=ema_decay)
                rvq.kmeans_init(warmup_batch)
                rvq.train()
                z_q, _, _ = rvq(warmup_batch)
                perplexity = sum(s.perplexity() for s in rvq.stages) / num_stages
            recon_error = (warmup_batch - z_q).pow(2).mean().item()
            results.append(
                CapacitySweepPoint(
                    num_codes=num_codes, num_stages=num_stages, perplexity=perplexity, reconstruction_error=recon_error
                )
            )
    return results


# --- 7. Renderer variants (a/b/c) ([R-3]) ----------------------------------


def renderer_variants(code_indices: list[int], renderers: dict[str, Renderer]) -> dict[str, str]:
    """Renders the same code stack through every provided renderer variant
    so outputs can be compared side by side (length, token count once fed
    to a real tokenizer, human legibility for (a)/(b) vs opacity for (c)).
    """
    return {name: renderer.render(code_indices) for name, renderer in renderers.items()}


# --- 8. Reward metric M variants ([R-5]) -----------------------------------


def reward_metric_variants(
    pairs: list[tuple[str, str]],  # (prediction, reference)
    metrics: dict[str, Callable[[str, str], float]],
) -> dict[str, list[float]]:
    """Scores the same prediction/reference pairs under every candidate
    metric — [R-5]'s "ablate explicitly; a wrong M silently yields a
    metric-gaming compiler" starts with just seeing where metrics disagree.
    """
    return {name: [metric(pred, ref) for pred, ref in pairs] for name, metric in metrics.items()}


# --- 12. Per-user vs per-role code granularity -----------------------------


def per_user_vs_per_role(store: CodeStore, user_ids: list[str], role_id: str) -> dict[str, list[int]]:
    """Compares each user's individually-assigned code stack against the
    role-level default — a large gap suggests per-user granularity is
    carrying real signal; near-identical stacks suggest role-level
    granularity would suffice with far less storage.
    """
    per_user = {uid: store.get(uid, role_id=role_id).code_indices for uid in user_ids}
    role_default = store._role_defaults.get(role_id, [])
    return {"per_user": per_user, "role_default": role_default}


# --- 13. Cold-start strategies (§9.2) --------------------------------------


@dataclass
class ColdStartResult:
    strategy: str
    code_indices: list[int]


def cold_start_strategies(store: CodeStore, new_user_id: str, role_id: str | None) -> list[ColdStartResult]:
    """Exercises all three cold-start tiers (§9.2: role default, nearest-user
    fallback, empty stack) for the SAME new user by clearing state between
    calls, so their outputs can be compared directly rather than inferred
    from whichever tier happened to fire.
    """
    results = []

    if role_id is not None and role_id in store._role_defaults:
        results.append(ColdStartResult("role_default", store._role_defaults[role_id]))

    saved_role_defaults = store._role_defaults
    store._role_defaults = {}
    try:
        if store._user_latents:
            nearest = store._cold_start(new_user_id, None)
            results.append(ColdStartResult("nearest_user", nearest.code_indices))
    finally:
        store._role_defaults = saved_role_defaults

    saved_latents = store._user_latents
    saved_defaults = store._role_defaults
    store._user_latents, store._role_defaults = {}, {}
    try:
        empty = store._cold_start(new_user_id, None)
        results.append(ColdStartResult("empty_stack", empty.code_indices))
    finally:
        store._user_latents, store._role_defaults = saved_latents, saved_defaults

    return results


# --- 14. Online-update stability ([R-20]) ----------------------------------


def online_update_stability(
    vq: VectorQuantizer,
    update_batches: list[Tensor],
    eval_fn: Callable[[], float],
) -> list[float]:
    """Applies a sequence of online codebook updates and tracks held-out
    quality after each one — [R-20]'s "measure quality on a fixed held-out
    set after each codebook update" made concrete as a list you can plot.
    """
    from compiler.online.codebook_update import apply_online_update

    scores = [eval_fn()]
    for batch in update_batches:
        report = apply_online_update(vq, batch, eval_fn=eval_fn)
        scores.append(report.held_out_metric_after)
    return scores
