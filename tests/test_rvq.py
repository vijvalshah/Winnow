import pytest

torch = pytest.importorskip("torch")

from compiler.codebook.rvq import ResidualVQ


def test_forward_shapes_and_indices_per_stage():
    rvq = ResidualVQ(num_stages=3, num_codes=8, code_dim=4)
    z = torch.randn(5, 4)
    z_q, indices_per_stage, loss = rvq(z)
    assert z_q.shape == z.shape
    assert len(indices_per_stage) == 3
    for indices in indices_per_stage:
        assert (indices >= 0).all() and (indices < 8).all()
    assert torch.isfinite(loss)


def test_residual_shrinks_across_stages():
    rvq = ResidualVQ(num_stages=2, num_codes=16, code_dim=4, ema_decay=0.5)
    rvq.train()
    z = torch.randn(30, 4)
    for _ in range(20):
        rvq(z)
    z_q, _, _ = rvq(z)
    # more stages should reconstruct at least as well as a single flat VQ
    err = (z - z_q).pow(2).mean().item()
    single_stage_err = (z - rvq.stages[0](z)[0]).pow(2).mean().item()
    assert err <= single_stage_err + 1e-4
