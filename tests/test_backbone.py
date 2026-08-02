import pytest

torch = pytest.importorskip("torch")

from compiler.encoder.backbone import Backbone


@pytest.fixture(scope="module")
def backbone():
    return Backbone(device="cpu")


def test_forward_shapes(backbone):
    texts = ["hello world", "a much longer sentence to test padding behavior across a batch"]
    batch = backbone.forward(texts)
    B, T, H = batch.hidden_states.shape
    assert B == 2
    assert H == backbone.hidden_size
    assert batch.pooled.shape == (2, H)
    assert batch.attention_mask.shape == (2, T)
    assert len(batch.offsets) == 2


def test_encode_eval_no_grad(backbone):
    batch = backbone.encode_eval(["test sentence"])
    assert not batch.hidden_states.requires_grad
