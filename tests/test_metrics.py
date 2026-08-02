import pytest

from compiler.reward.metrics import exact_match, token_f1, embedding_cosine


def test_exact_match():
    assert exact_match("Hello World!", "hello world") == 1.0
    assert exact_match("hello world", "goodbye world") == 0.0


def test_token_f1_partial_overlap():
    score = token_f1("the cat sat on the mat", "the cat sat")
    assert 0 < score < 1


def test_token_f1_identical():
    assert token_f1("same text here", "same text here") == 1.0


def test_token_f1_empty_both():
    assert token_f1("", "") == 1.0


def test_token_f1_empty_one_side():
    assert token_f1("something", "") == 0.0


def test_embedding_cosine_factory_uses_injected_embed_fn():
    def fake_embed(texts):
        # deterministic fake embeddings: identical texts -> identical vectors
        return [[float(len(t)), float(sum(map(ord, t)) % 97)] for t in texts]

    metric = embedding_cosine(fake_embed)
    assert metric("abc", "abc") == pytest.approx(1.0)
