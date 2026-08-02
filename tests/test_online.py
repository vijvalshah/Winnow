import pytest

torch = pytest.importorskip("torch")

from compiler.codebook.store import CodeStore
from compiler.codebook.vq import VectorQuantizer
from compiler.online.codebook_update import apply_online_update
from compiler.online.replay import ReservoirBuffer
from compiler.online.requantize import HistoryEntry, recency_weighted_latent, requantize_user


def test_recency_weighted_latent_favors_recent_entries():
    old = HistoryEntry(latent=torch.tensor([0.0, 0.0]), timestamp=0.0)
    recent = HistoryEntry(latent=torch.tensor([10.0, 10.0]), timestamp=1000.0)
    result = recency_weighted_latent([old, recent], half_life_seconds=10.0, now=1000.0)
    # recent entry should dominate heavily given a short half-life
    assert result[0].item() > 5.0


def test_recency_weighted_latent_equal_weight_with_infinite_half_life():
    a = HistoryEntry(latent=torch.tensor([0.0, 0.0]), timestamp=0.0)
    b = HistoryEntry(latent=torch.tensor([10.0, 10.0]), timestamp=1000.0)
    result = recency_weighted_latent([a, b], half_life_seconds=1e12, now=1000.0)
    assert torch.allclose(result, torch.tensor([5.0, 5.0]), atol=1e-3)


def test_recency_weighted_latent_rejects_empty_history():
    with pytest.raises(ValueError):
        recency_weighted_latent([], half_life_seconds=10.0, now=0.0)


def test_requantize_user_updates_store():
    vq = VectorQuantizer(num_codes=8, code_dim=2)
    store = CodeStore(vq)
    history = [HistoryEntry(latent=torch.tensor([1.0, 1.0]), timestamp=0.0)]
    stack = requantize_user("u1", history, store, half_life_seconds=100.0, now=0.0)
    assert store.get("u1").code_indices == stack.code_indices


def test_reservoir_buffer_respects_capacity():
    buf = ReservoirBuffer(capacity=5, seed=0)
    buf.extend(list(range(1000)))
    assert len(buf) == 5
    assert buf.n_seen == 1000


def test_reservoir_buffer_sample_no_replacement():
    buf = ReservoirBuffer(capacity=10, seed=0)
    buf.extend(list(range(10)))
    sample = buf.sample(5)
    assert len(sample) == 5
    assert len(set(sample)) == 5


def test_apply_online_update_reports_perplexity_change():
    vq = VectorQuantizer(num_codes=4, code_dim=4, ema_decay=0.5)
    new_latents = torch.randn(20, 4) * 3
    report = apply_online_update(vq, new_latents)
    assert report.n_examples == 20
    assert report.held_out_metric_before is None
    assert not report.regressed()  # no eval_fn provided -> never flags regression


def test_apply_online_update_detects_regression_via_eval_fn():
    vq = VectorQuantizer(num_codes=4, code_dim=4)
    calls = {"n": 0}

    def eval_fn():
        calls["n"] += 1
        return 0.9 if calls["n"] == 1 else 0.5  # quality drops after update

    report = apply_online_update(vq, torch.randn(10, 4), eval_fn=eval_fn)
    assert report.regressed()
