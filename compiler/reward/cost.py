"""Token/retrieval/latency pricing (DESIGN.md §11, populated in COST_MODEL.md).

lambda_ret is derived from C_retrieval here, not hand-tuned ([R-24]) — the
derivation is written down so the reward function stays economically
grounded. Update PRICE_PER_INPUT_TOKEN / PRICE_PER_OUTPUT_TOKEN if the
target deployment model or its pricing changes (see shared/models.md).
"""

from __future__ import annotations

from dataclasses import dataclass

# Claude Sonnet 5 post-intro pricing, per COST_MODEL.md (conservative choice —
# intro pricing expires 2026-08-31, inside this project's likely timeline).
PRICE_PER_INPUT_TOKEN = 3.00 / 1_000_000
PRICE_PER_OUTPUT_TOKEN = 15.00 / 1_000_000

# Placeholder until measured against the real deployment's retriever/reranker
# stack — COST_MODEL.md flags this as the single most consequential unmeasured
# input; the [R-24] swing case.
COST_PER_RETRIEVAL_CALL = 0.0005

# Placeholder — real deployment latency budget in $/second-of-added-latency.
# Zero until a product SLA gives this a real value; do not invent a number here.
COST_PER_SECOND_LATENCY = 0.0


@dataclass
class CostWeights:
    lambda_tok: float
    lambda_ret: float
    lambda_lat: float

    @classmethod
    def derived(cls) -> "CostWeights":
        """Derive lambda coefficients from real prices (§6.5, [R-24]) rather
        than hand-tuning. lambda_tok is priced directly from token cost;
        lambda_ret from the retrieval-call cost; lambda_lat left at zero
        until a real latency SLA exists.
        """
        return cls(
            lambda_tok=PRICE_PER_OUTPUT_TOKEN,  # reward is scored per output token equivalent
            lambda_ret=COST_PER_RETRIEVAL_CALL,
            lambda_lat=COST_PER_SECOND_LATENCY,
        )


def token_cost(tokens_in: int, tokens_out: int) -> float:
    return tokens_in * PRICE_PER_INPUT_TOKEN + tokens_out * PRICE_PER_OUTPUT_TOKEN


def query_cost(
    tokens_in: int,
    tokens_out: int,
    retrieval_calls_issued: int,
    latency_seconds: float = 0.0,
) -> float:
    weights = CostWeights.derived()
    return (
        token_cost(tokens_in, tokens_out)
        + retrieval_calls_issued * weights.lambda_ret
        + latency_seconds * weights.lambda_lat
    )
