"""Correctness test, not just a smoke test: verifies GRPO policy gradient
actually shifts the routing head's action distribution toward
higher-reward actions over training, using a synthetic ground-truth reward
(reward=1 if the sampled action's skip flag matches the triple's known
correct answer, else 0) where the right behavior is unambiguous.
"""

import pytest

torch = pytest.importorskip("torch")

from compiler.data.triples import RoutingObserved, Triple
from compiler.encoder.backbone import Backbone
from compiler.encoder.routing import build_action_space, RoutingHead
from compiler.train.s4_rl_fidelity import S4Config, S4Trainer


def make_triples(n: int, should_skip: bool):
    return [
        Triple(
            id=f"t{i}",
            query=f"query number {i} about a topic that should {'skip' if should_skip else 'retrieve'}",
            candidates=["a", "b"],
            accepted="answer",
            source="test",
            routing_observed=RoutingObserved(retrieval_was_necessary=not should_skip),
        )
        for i in range(n)
    ]


def _skip_probability(routing_head: RoutingHead, backbone: Backbone, triple: Triple) -> float:
    descriptor = f"{triple.query} [user:anon] [role:default]"
    with torch.no_grad():
        pooled = backbone.encode_eval([descriptor]).pooled
        probs = torch.softmax(routing_head.logits(pooled), dim=-1)[0]
    skip_indices = [i for i, spec in enumerate(routing_head.action_space) if spec.skip]
    return sum(probs[i].item() for i in skip_indices)


def test_grpo_training_increases_probability_of_correct_action():
    backbone = Backbone(device="cpu")
    # tiny action space: skip, plus exactly one non-skip action -> unambiguous target
    action_space = build_action_space(corpora_universe=["docs"], k_values=(4,), tools=("vector",))
    assert len(action_space) == 2  # [skip, (docs, k=4, vector)]

    routing = RoutingHead(hidden_size=backbone.hidden_size, action_space=action_space)

    # ground truth: these queries should always SKIP retrieval
    triples = make_triples(6, should_skip=True)

    def reward_fn(triple, action):
        truth_skip = not triple.routing_observed.retrieval_was_necessary
        return 1.0 if action.skip == truth_skip else 0.0

    before = sum(_skip_probability(routing, backbone, t) for t in triples) / len(triples)

    trainer = S4Trainer(backbone, routing, reward_fn, S4Config(epochs=15, group_size=8, lr=5e-3))
    losses = trainer.fit(triples)

    after = sum(_skip_probability(routing, backbone, t) for t in triples) / len(triples)

    assert len(losses) == 15 * len(triples)
    assert after > before, (
        f"GRPO training should increase P(skip) toward the ground truth (skip=True) "
        f"but went from {before:.3f} to {after:.3f}"
    )
