import pytest

torch = pytest.importorskip("torch")

from compiler.encoder.routing import build_action_space, RoutingHead


def test_build_action_space_includes_skip():
    space = build_action_space(corpora_universe=["a", "b", "c"])
    assert any(a.skip for a in space)
    assert len(space) <= 200


def test_build_action_space_raises_above_200():
    from compiler.encoder.routing import RoutingActionSpec

    huge_space = [RoutingActionSpec(skip=False, corpora=("x",), k=1, tool="vector")] * 201
    with pytest.raises(ValueError):
        RoutingHead(hidden_size=4, action_space=huge_space)


def test_sample_and_argmax_return_valid_actions():
    space = build_action_space(corpora_universe=["a", "b"])
    head = RoutingHead(hidden_size=4, action_space=space)
    pooled = torch.randn(3, 4)

    actions, log_probs, entropy = head.sample(pooled)
    assert len(actions) == 3
    assert log_probs.shape == (3,)
    assert entropy.shape == (3,)

    argmax_actions = head.argmax(pooled)
    assert len(argmax_actions) == 3
    for a in argmax_actions:
        assert isinstance(a.skip, bool)
