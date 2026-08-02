import pytest

torch = pytest.importorskip("torch")

from compiler.data.adapters.synthetic import generate
from compiler.data.triples import RoutingObserved, Triple
from compiler.encoder.backbone import Backbone
from compiler.encoder.routing import RoutingHead, build_action_space
from compiler.train.s2_routing import (
    InsufficientSkipSignal,
    S2Config,
    S2Trainer,
    measure_skip_base_rate_from_triples,
    triple_to_target_index,
)


def make_all_necessary_triples(n=20):
    return [
        Triple(
            id=f"t{i}",
            query=f"query {i}",
            candidates=["a", "b"],
            accepted="answer",
            source="test",
            routing_observed=RoutingObserved(
                corpora_hit=["docs"], k_used=4, tool="vector", retrieval_was_necessary=True
            ),
        )
        for i in range(n)
    ]


def test_triple_to_target_index_maps_skip():
    action_space = build_action_space(corpora_universe=["docs"])
    t = Triple(
        id="t1", query="q", candidates=[], accepted="a", source="test",
        routing_observed=RoutingObserved(retrieval_was_necessary=False),
    )
    idx = triple_to_target_index(t, action_space)
    assert action_space[idx].skip is True


def test_triple_to_target_index_maps_non_skip_to_matching_corpus():
    action_space = build_action_space(corpora_universe=["docs", "tickets"])
    t = Triple(
        id="t1", query="q", candidates=[], accepted="a", source="test",
        routing_observed=RoutingObserved(corpora_hit=["tickets"], k_used=4, tool="vector", retrieval_was_necessary=True),
    )
    idx = triple_to_target_index(t, action_space)
    assert action_space[idx].skip is False
    assert "tickets" in action_space[idx].corpora


def test_measure_skip_base_rate_from_triples_synthetic():
    triples = generate(n=100, seed=1)
    rate = measure_skip_base_rate_from_triples(triples)
    assert 0.0 <= rate <= 1.0


def test_s2_trainer_raises_below_gate_threshold():
    backbone = Backbone(device="cpu")
    action_space = build_action_space(corpora_universe=["docs"])
    routing = RoutingHead(hidden_size=backbone.hidden_size, action_space=action_space)
    trainer = S2Trainer(backbone, routing, S2Config(epochs=1, batch_size=4))

    all_necessary = make_all_necessary_triples(20)  # 0% skip rate
    with pytest.raises(InsufficientSkipSignal):
        trainer.fit(all_necessary)


def test_s2_trainer_trains_when_gate_passes():
    backbone = Backbone(device="cpu")
    action_space = build_action_space(corpora_universe=["docs"])
    routing = RoutingHead(hidden_size=backbone.hidden_size, action_space=action_space)
    trainer = S2Trainer(backbone, routing, S2Config(epochs=1, batch_size=4))

    triples = generate(n=50, seed=2)  # ~15% skip rate by construction
    rate = measure_skip_base_rate_from_triples(triples)
    if rate < 0.05:
        pytest.skip("synthetic seed produced too few skip examples for this run")

    losses = trainer.fit(triples)
    assert len(losses) > 0
    assert all(l >= 0 for l in losses)
