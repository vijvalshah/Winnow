from compiler.reward.cost import query_cost, token_cost, CostWeights


def test_token_cost_scales_with_tokens():
    assert token_cost(0, 0) == 0
    assert token_cost(1000, 0) > 0
    assert token_cost(0, 1000) > token_cost(1000, 0)  # output priced higher than input


def test_query_cost_increases_with_retrieval_calls():
    base = query_cost(1000, 100, retrieval_calls_issued=0)
    with_retrieval = query_cost(1000, 100, retrieval_calls_issued=5)
    assert with_retrieval > base


def test_cost_weights_derived_are_positive_or_zero():
    weights = CostWeights.derived()
    assert weights.lambda_tok > 0
    assert weights.lambda_ret > 0
    assert weights.lambda_lat >= 0
