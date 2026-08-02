from compiler.reward.budget import hard_tolerance_penalty, lagrangian_penalty, compression_ratio


def test_hard_tolerance_passes_through_within_band():
    r = hard_tolerance_penalty(reward=0.8, compressed_len=40, original_len=100, rho=0.4, tolerance=5)
    assert r == 0.8


def test_hard_tolerance_penalizes_outside_band():
    r = hard_tolerance_penalty(reward=0.8, compressed_len=90, original_len=100, rho=0.4, tolerance=5, r0=-1.0)
    assert r == -1.0


def test_lagrangian_no_penalty_when_under_budget():
    r = lagrangian_penalty(reward=0.8, compressed_len=30, original_len=100, rho=0.4, lam=1.0)
    assert r == 0.8


def test_lagrangian_penalizes_over_budget():
    r = lagrangian_penalty(reward=0.8, compressed_len=60, original_len=100, rho=0.4, lam=1.0)
    assert r < 0.8


def test_compression_ratio():
    assert compression_ratio(100, 40) == 2.5
    assert compression_ratio(100, 0) == 100  # guards div-by-zero
