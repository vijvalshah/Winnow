import pytest

torch = pytest.importorskip("torch")

from compiler.codebook.vq import VectorQuantizer


def test_forward_returns_valid_indices_and_finite_loss():
    vq = VectorQuantizer(num_codes=8, code_dim=4)
    z = torch.randn(5, 4)
    z_q, indices, loss = vq(z)
    assert z_q.shape == z.shape
    assert (indices >= 0).all() and (indices < 8).all()
    assert torch.isfinite(loss)


def test_straight_through_gradient_flows_to_input():
    vq = VectorQuantizer(num_codes=8, code_dim=4)
    z = torch.randn(5, 4, requires_grad=True)
    z_q, _, loss = vq(z)
    z_q.sum().backward()
    assert z.grad is not None
    assert torch.isfinite(z.grad).all()


def test_ema_update_changes_codebook_during_training():
    vq = VectorQuantizer(num_codes=4, code_dim=4, ema_decay=0.5)
    vq.train()
    before = vq.embed.clone()
    z = torch.randn(20, 4) * 5  # push away from random init
    for _ in range(10):
        vq(z)
    assert not torch.allclose(before, vq.embed)


def test_kmeans_init_uses_provided_samples():
    vq = VectorQuantizer(num_codes=4, code_dim=2)
    warmup = torch.tensor([[0.0, 0.0]] * 10 + [[10.0, 10.0]] * 10)
    vq.kmeans_init(warmup)
    # codes should now be near the two clusters, not arbitrary random init
    dists_to_clusters = torch.cdist(vq.embed, torch.tensor([[0.0, 0.0], [10.0, 10.0]]))
    assert (dists_to_clusters.min(dim=1).values < 5.0).all()


def test_perplexity_is_positive():
    vq = VectorQuantizer(num_codes=4, code_dim=4)
    vq.train()
    z = torch.randn(20, 4)
    vq(z)
    assert vq.perplexity() > 0
