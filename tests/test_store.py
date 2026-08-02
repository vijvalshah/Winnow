import pytest

torch = pytest.importorskip("torch")

from compiler.codebook.store import CodeStore
from compiler.codebook.vq import VectorQuantizer


def test_assign_and_get_roundtrip():
    vq = VectorQuantizer(num_codes=8, code_dim=4)
    store = CodeStore(vq)
    z = torch.randn(4)
    stack = store.assign("user1", z)
    fetched = store.get("user1")
    assert fetched.code_indices == stack.code_indices
    assert fetched.user_id == "user1"


def test_cold_start_role_default():
    vq = VectorQuantizer(num_codes=8, code_dim=4)
    store = CodeStore(vq)
    store.set_role_default("support-agent", [2, 5])
    stack = store.get("new-user", role_id="support-agent")
    assert stack.code_indices == [2, 5]


def test_cold_start_nearest_user_fallback():
    vq = VectorQuantizer(num_codes=8, code_dim=4)
    store = CodeStore(vq)
    store.assign("user1", torch.randn(4))
    stack = store.get("brand-new-user")
    assert stack.code_indices == store.get("user1").code_indices


def test_cold_start_empty_stack_when_nothing_available():
    vq = VectorQuantizer(num_codes=8, code_dim=4)
    store = CodeStore(vq)
    stack = store.get("nobody-seen-yet")
    assert stack.code_indices == []


def test_assign_does_not_change_vq_training_mode():
    vq = VectorQuantizer(num_codes=8, code_dim=4)
    vq.train()
    store = CodeStore(vq)
    store.assign("user1", torch.randn(4))
    assert vq.training is True
