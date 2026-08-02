from unittest.mock import MagicMock

from compiler.data.teacher_retention import heuristic_labels, openai_labels, span_labels_to_token_labels
from compiler.data.triples import Triple


def test_heuristic_labels_marks_matching_tokens():
    text = "cats sit quietly"
    offsets = [(0, 4), (5, 8), (9, 16)]  # "cats", "sit", "quietly"
    accepted = "cats sit on the mat"
    labels = heuristic_labels(text, accepted, offsets)
    assert labels == [1, 1, 0]


def test_heuristic_labels_special_tokens_dropped():
    text = "x"
    offsets = [(0, 0), (0, 1), (1, 1)]  # CLS, "x", SEP
    labels = heuristic_labels(text, "x", offsets)
    assert labels[0] == 0
    assert labels[2] == 0


def test_span_labels_to_token_labels_expands_correctly():
    candidates = ["keep this span.", "drop this one."]
    full_text = "keep this span. drop this one."
    span_labels = [1, 0]
    offsets = [(0, 4), (5, 9), (10, 14), (16, 20), (21, 25), (26, 30)]
    token_labels = span_labels_to_token_labels(span_labels, candidates, full_text, offsets)
    assert token_labels[:3] == [1, 1, 1]
    assert token_labels[3:] == [0, 0, 0]


def _fake_client(response_text: str) -> MagicMock:
    fake_response = MagicMock()
    fake_response.choices = [MagicMock(message=MagicMock(content=response_text))]
    client = MagicMock()
    client.chat.completions.create.return_value = fake_response
    return client


def test_openai_labels_parses_json_array():
    triple = Triple(id="t1", query="q", candidates=["a", "b", "c"], accepted="acc", source="test")
    client = _fake_client("[1, 0, 1]")
    labels = openai_labels(triple, client=client)
    assert labels == [1, 0, 1]


def test_openai_labels_strips_markdown_fences():
    # real gpt-4o-mini behavior, observed live: wraps JSON in ```json ... ```
    # even when the prompt says "output nothing else"
    triple = Triple(id="t1", query="q", candidates=["a", "b"], accepted="acc", source="test")
    client = _fake_client("```json\n[1, 1]\n```")
    labels = openai_labels(triple, client=client)
    assert labels == [1, 1]


def test_openai_labels_raises_on_length_mismatch():
    import pytest

    triple = Triple(id="t1", query="q", candidates=["a", "b", "c"], accepted="acc", source="test")
    client = _fake_client("[1, 0]")  # only 2 labels for 3 candidates
    with pytest.raises(ValueError):
        openai_labels(triple, client=client)
