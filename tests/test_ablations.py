import pytest

torch = pytest.importorskip("torch")

from compiler.codebook.render import FixedFragmentRenderer, OpaqueTokenRenderer
from compiler.codebook.store import CodeStore
from compiler.codebook.vq import VectorQuantizer
from compiler.encoder.backbone import Backbone
from compiler.encoder.retention import RetentionHead
from compiler.encoder.routing import RoutingHead, build_action_space
from compiler.eval.ablations import (
    BLOCKED_ABLATIONS,
    NOT_YET_RUN_ABLATIONS,
    capacity_sweep,
    codebook_on_off,
    cold_start_strategies,
    online_update_stability,
    per_user_vs_per_role,
    renderer_variants,
    reward_metric_variants,
)
from compiler.reward.metrics import exact_match, token_f1
from compiler.serve.api import Compiler


def test_blocked_ablations_documents_all_missing_items():
    assert set(BLOCKED_ABLATIONS.keys()) == {5, 9, 10, 11}
    assert set(NOT_YET_RUN_ABLATIONS.keys()) == {1, 3}
    for reason in {**BLOCKED_ABLATIONS, **NOT_YET_RUN_ABLATIONS}.values():
        assert len(reason) > 10  # not a placeholder empty string


def test_renderer_variants_compares_outputs():
    renderers = {"fixed": FixedFragmentRenderer(num_codes=4), "opaque": OpaqueTokenRenderer()}
    out = renderer_variants([0, 2], renderers)
    assert out["fixed"] != out["opaque"]
    assert "code_0" in out["opaque"]


def test_reward_metric_variants_scores_all_metrics():
    pairs = [("hello world", "hello world"), ("foo bar", "baz qux")]
    metrics = {"exact_match": exact_match, "token_f1": token_f1}
    out = reward_metric_variants(pairs, metrics)
    assert out["exact_match"] == [1.0, 0.0]
    assert out["token_f1"][0] == 1.0


def test_capacity_sweep_reports_per_config_metrics():
    torch.manual_seed(0)
    warmup = torch.randn(40, 4)
    results = capacity_sweep(warmup, num_codes_options=[4, 8], num_stages_options=[1, 2])
    assert len(results) == 4
    for r in results:
        assert r.perplexity > 0
        assert r.reconstruction_error >= 0


def test_cold_start_strategies_covers_all_three_tiers():
    vq = VectorQuantizer(num_codes=4, code_dim=4)
    store = CodeStore(vq)
    store.set_role_default("support", [1, 2])
    store.assign("existing-user", torch.randn(4))

    results = cold_start_strategies(store, "brand-new-user", role_id="support")
    strategies = {r.strategy for r in results}
    assert strategies == {"role_default", "nearest_user", "empty_stack"}


def test_per_user_vs_per_role():
    vq = VectorQuantizer(num_codes=4, code_dim=4)
    store = CodeStore(vq)
    store.set_role_default("agent", [0, 1])
    store.assign("u1", torch.randn(4), role_id="agent")
    store.assign("u2", torch.randn(4), role_id="agent")

    out = per_user_vs_per_role(store, ["u1", "u2"], "agent")
    assert set(out["per_user"].keys()) == {"u1", "u2"}
    assert out["role_default"] == [0, 1]


def test_online_update_stability_tracks_scores_over_updates():
    vq = VectorQuantizer(num_codes=4, code_dim=4)
    calls = {"n": 0}

    def eval_fn():
        calls["n"] += 1
        return 1.0 / calls["n"]  # monotonically decreasing, easy to check length

    batches = [torch.randn(10, 4), torch.randn(10, 4)]
    scores = online_update_stability(vq, batches, eval_fn)
    assert len(scores) == 3  # initial + one per batch


def test_codebook_on_off_produces_different_or_equal_but_valid_results():
    backbone = Backbone(device="cpu")
    action_space = build_action_space(corpora_universe=["docs"])
    routing = RoutingHead(hidden_size=backbone.hidden_size, action_space=action_space)
    retention = RetentionHead(hidden_size=backbone.hidden_size)
    vq = VectorQuantizer(num_codes=4, code_dim=backbone.hidden_size)
    store = CodeStore(vq)
    renderer = FixedFragmentRenderer(num_codes=4)
    compiler = Compiler(backbone, routing, retention, vq, store, renderer)

    store.assign("u1", torch.randn(backbone.hidden_size))

    class FakeRetriever:
        def retrieve(self, query, corpora, k, tool):
            return ["some retrieved context here"]

    result = codebook_on_off(compiler, ["what happened?"], "u1", FakeRetriever(), budget=0.5)
    assert len(result.with_codes) == 1
    assert len(result.without_codes) == 1
    # restoring state afterward — store should still have the original code stack
    assert store.get("u1").code_indices != []
