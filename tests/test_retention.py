import pytest

torch = pytest.importorskip("torch")

from compiler.encoder.retention import RetentionHead


def test_select_is_order_preserving_and_respects_rho():
    head = RetentionHead(hidden_size=4)
    torch.manual_seed(0)
    hidden = torch.randn(1, 10, 4)
    mask = torch.ones(1, 10, dtype=torch.long)

    selected = head.select(hidden, mask, rho=0.3)
    assert len(selected) == 1
    indices = selected[0]
    assert indices == sorted(indices)  # order-preserving, not score-order
    assert len(indices) == 3  # ceil(0.3 * 10)


def test_select_respects_attention_mask():
    head = RetentionHead(hidden_size=4)
    torch.manual_seed(0)
    hidden = torch.randn(1, 10, 4)
    mask = torch.zeros(1, 10, dtype=torch.long)
    mask[0, :4] = 1  # only first 4 tokens are real

    selected = head.select(hidden, mask, rho=0.5)[0]
    assert all(i < 4 for i in selected)


def test_loss_is_finite_and_masked():
    head = RetentionHead(hidden_size=4)
    hidden = torch.randn(2, 5, 4)
    labels = torch.tensor([[1, 0, 1, 0, 0], [1, 1, 0, 0, 0]])
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]])
    loss = head.loss(hidden, labels, mask)
    assert torch.isfinite(loss)
    assert loss.item() >= 0
