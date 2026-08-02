import pytest

torch = pytest.importorskip("torch")

from compiler.codebook.render import FixedFragmentRenderer
from compiler.codebook.store import CodeStore
from compiler.codebook.vq import VectorQuantizer
from compiler.encoder.backbone import Backbone
from compiler.encoder.retention import RetentionHead
from compiler.encoder.routing import RoutingHead, build_action_space
from compiler.serve.api import Compiler


class FakeRetriever:
    def retrieve(self, query, corpora, k, tool):
        return [f"span about {c} relevant to {query}" for c in corpora] * max(1, k // max(1, len(corpora)))


@pytest.fixture(scope="module")
def compiler_instance():
    backbone = Backbone(device="cpu")
    action_space = build_action_space(corpora_universe=["docs", "tickets"])
    routing = RoutingHead(hidden_size=backbone.hidden_size, action_space=action_space)
    retention = RetentionHead(hidden_size=backbone.hidden_size)
    vq = VectorQuantizer(num_codes=8, code_dim=backbone.hidden_size)
    store = CodeStore(vq)
    renderer = FixedFragmentRenderer(num_codes=8)
    return Compiler(backbone, routing, retention, vq, store, renderer)


def test_compile_skip_path_never_calls_retriever(compiler_instance):
    # force skip=True regardless of learned weights by monkeypatching argmax
    compiler_instance.routing_head.argmax = lambda pooled: [
        compiler_instance.routing_head._to_action(0)  # index 0 is the skip action per build_action_space
    ]
    result = compiler_instance.compile("what is the refund policy?", user_id="u1")
    assert result.routing.skip is True
    assert result.stats.retrieval_calls_skipped == 1
    assert result.stats.retrieval_calls_issued == 0
    assert result.prompt  # never empty


def test_compile_retrieve_path_requires_retriever(compiler_instance):
    # force a non-skip action
    non_skip_idx = next(
        i for i, a in enumerate(compiler_instance.routing_head.action_space) if not a.skip
    )
    compiler_instance.routing_head.argmax = lambda pooled: [
        compiler_instance.routing_head._to_action(non_skip_idx)
    ]
    with pytest.raises(ValueError):
        compiler_instance.compile("what is the refund policy?", user_id="u1", retriever=None)


def test_compile_retrieve_path_with_retriever(compiler_instance):
    non_skip_idx = next(
        i for i, a in enumerate(compiler_instance.routing_head.action_space) if not a.skip
    )
    compiler_instance.routing_head.argmax = lambda pooled: [
        compiler_instance.routing_head._to_action(non_skip_idx)
    ]
    result = compiler_instance.compile(
        "what is the refund policy?", user_id="u1", retriever=FakeRetriever(), budget=0.5
    )
    assert result.stats.retrieval_calls_issued == 1
    assert 0.0 < result.stats.achieved_retention <= 1.0
    assert result.prompt


def test_compile_anonymous_user_gets_cold_start_stack(compiler_instance):
    compiler_instance.routing_head.argmax = lambda pooled: [
        compiler_instance.routing_head._to_action(0)
    ]
    result = compiler_instance.compile("hello")
    assert isinstance(result.codes, list)
