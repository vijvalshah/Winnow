import pytest

torch = pytest.importorskip("torch")

from compiler.codebook.render import FixedFragmentRenderer, PhraseBankRenderer, OpaqueTokenRenderer


def test_fixed_fragment_renderer_deterministic():
    r = FixedFragmentRenderer(num_codes=4)
    out1 = r.render([0, 2])
    out2 = r.render([0, 2])
    assert out1 == out2
    assert "[style-code-0]" in out1


def test_fixed_fragment_renderer_custom_fragments():
    r = FixedFragmentRenderer(num_codes=2, fragments={0: "formal tone", 1: "casual tone"})
    assert r.render([0, 1]) == "formal tone casual tone"


def test_opaque_token_renderer():
    r = OpaqueTokenRenderer()
    assert r.render([3, 7]) == "<code_3> <code_7>"


def test_phrase_bank_renderer_hash_fallback_deterministic():
    r = PhraseBankRenderer(phrase_bank=["be concise", "be formal", "use bullet points"])
    out1 = r.render([0, 1, 2])
    out2 = r.render([0, 1, 2])
    assert out1 == out2


def test_phrase_bank_renderer_uses_embeddings_when_provided():
    bank = ["be concise", "be formal"]
    embeddings = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    r = PhraseBankRenderer(phrase_bank=bank, phrase_embeddings=embeddings)
    code_emb = torch.tensor([[0.9, 0.1]])
    out = r.render([0], code_embeddings=code_emb)
    assert out == "be concise"


def test_phrase_bank_renderer_rejects_empty_bank():
    with pytest.raises(ValueError):
        PhraseBankRenderer(phrase_bank=[])
