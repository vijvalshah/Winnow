"""Correctness test: with a synthetic setup where retrieving genuinely
improves acceptance-metric reward (candidates contain the accepted text,
skipping does not), GRPO training under the FULL cost-aware acceptance
reward should shift routing probability toward retrieving — not just
toward whichever action happens to be cheaper.
"""

import pytest

torch = pytest.importorskip("torch")

from compiler.codebook.render import FixedFragmentRenderer
from compiler.codebook.store import CodeStore
from compiler.codebook.vq import VectorQuantizer
from compiler.data.triples import Triple
from compiler.encoder.backbone import Backbone
from compiler.encoder.retention import RetentionHead
from compiler.encoder.routing import RoutingHead, build_action_space
from compiler.reward.acceptance import AcceptanceReward
from compiler.reward.cost import CostWeights
from compiler.reward.metrics import token_f1
from compiler.serve.api import Compiler
from compiler.train.s5_rl_acceptance import S5Config, S5Trainer


class FixedAnswerRetriever:
    """Always returns candidates containing the accepted answer verbatim —
    makes "retrieve" the unambiguously better action for this metric.
    """

    def retrieve(self, query, corpora, k, tool):
        return ["the cat sat quietly on the warm mat all afternoon"] * max(1, k)


def _retrieve_probability(routing_head: RoutingHead, backbone: Backbone, triple: Triple) -> float:
    descriptor = f"{triple.query} [user:anon] [role:default]"
    with torch.no_grad():
        pooled = backbone.encode_eval([descriptor]).pooled
        probs = torch.softmax(routing_head.logits(pooled), dim=-1)[0]
    non_skip_indices = [i for i, spec in enumerate(routing_head.action_space) if not spec.skip]
    return sum(probs[i].item() for i in non_skip_indices)


def test_grpo_training_favors_retrieval_when_it_improves_reward():
    backbone = Backbone(device="cpu")
    action_space = build_action_space(corpora_universe=["docs"], k_values=(4,), tools=("vector",))
    assert len(action_space) == 2

    routing = RoutingHead(hidden_size=backbone.hidden_size, action_space=action_space)
    retention = RetentionHead(hidden_size=backbone.hidden_size)
    vq = VectorQuantizer(num_codes=4, code_dim=backbone.hidden_size)
    store = CodeStore(vq)
    renderer = FixedFragmentRenderer(num_codes=4)
    compiler = Compiler(backbone, routing, retention, vq, store, renderer)

    triples = [
        Triple(
            id=f"t{i}",
            query=f"describe what the cat was doing, case {i}",
            candidates=[],
            accepted="the cat sat quietly on the warm mat all afternoon",
            source="test",
        )
        for i in range(4)
    ]

    # small cost weights so the metric improvement dominates, but nonzero so
    # this is still exercising the real cost-aware formula, not metric-only
    reward = AcceptanceReward(
        metric_fn=token_f1,
        weights=CostWeights(lambda_tok=1e-5, lambda_ret=1e-4, lambda_lat=0.0),
    )
    retriever = FixedAnswerRetriever()

    before = sum(_retrieve_probability(routing, backbone, t) for t in triples) / len(triples)

    trainer = S5Trainer(compiler, reward, retriever, S5Config(epochs=10, group_size=6, lr=1e-2, budget=0.8))
    losses = trainer.fit(triples)

    after = sum(_retrieve_probability(routing, backbone, t) for t in triples) / len(triples)

    assert len(losses) == 10 * len(triples)
    assert after > before, (
        f"S5 training should increase P(retrieve) since retrieval strictly improves "
        f"the acceptance metric here, but went from {before:.3f} to {after:.3f}"
    )


def test_s5_trainer_does_not_update_retention_or_backbone():
    backbone = Backbone(device="cpu")
    action_space = build_action_space(corpora_universe=["docs"])
    routing = RoutingHead(hidden_size=backbone.hidden_size, action_space=action_space)
    retention = RetentionHead(hidden_size=backbone.hidden_size)
    vq = VectorQuantizer(num_codes=4, code_dim=backbone.hidden_size)
    store = CodeStore(vq)
    renderer = FixedFragmentRenderer(num_codes=4)
    compiler = Compiler(backbone, routing, retention, vq, store, renderer)

    reward = AcceptanceReward(metric_fn=token_f1)
    retriever = FixedAnswerRetriever()
    trainer = S5Trainer(compiler, reward, retriever, S5Config(epochs=1, group_size=2))

    assert all(not p.requires_grad for p in backbone.model.parameters())
    assert all(not p.requires_grad for p in retention.parameters())
    assert any(p.requires_grad for p in routing.parameters())
