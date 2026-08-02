from compiler.interfaces import CompileStats
from compiler.reward.acceptance import AcceptanceReward
from compiler.reward.cost import CostWeights
from compiler.reward.metrics import exact_match


def make_stats(**overrides):
    defaults = dict(
        tokens_in=100,
        tokens_out=20,
        retrieval_calls_issued=0,
        retrieval_calls_skipped=1,
        compiler_latency_ms=10.0,
        achieved_retention=0.4,
        requested_retention=0.4,
    )
    defaults.update(overrides)
    return CompileStats(**defaults)


def test_acceptance_reward_matches_metric_when_cost_is_zero():
    reward = AcceptanceReward(metric_fn=exact_match, weights=CostWeights(0.0, 0.0, 0.0))
    r = reward("hello", "hello", make_stats())
    assert r == 1.0


def test_acceptance_reward_penalizes_tokens_and_retrieval():
    weights = CostWeights(lambda_tok=0.01, lambda_ret=0.5, lambda_lat=0.0)
    reward = AcceptanceReward(metric_fn=exact_match, weights=weights)
    r = reward("hello", "hello", make_stats(tokens_in=100, tokens_out=20, retrieval_calls_issued=2))
    # metric=1.0, penalty = 0.01*120 + 0.5*2 = 1.2 + 1.0 = 2.2
    assert r == 1.0 - 2.2


def test_acceptance_reward_defaults_derive_real_weights():
    reward = AcceptanceReward(metric_fn=exact_match)
    assert reward.weights.lambda_tok > 0
