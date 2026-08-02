"""Mocked unit test — verifies prompt construction and response parsing
without calling the real API (that would cost money on every test run).
See scripts/openai_smoke.py for a real-API verification.
"""

from unittest.mock import MagicMock, patch

import pytest


def _make_fake_openai_module(response_text: str):
    fake_response = MagicMock()
    fake_response.choices = [MagicMock(message=MagicMock(content=response_text))]
    fake_client = MagicMock()
    fake_client.chat.completions.create.return_value = fake_response
    fake_openai_cls = MagicMock(return_value=fake_client)
    return fake_openai_cls, fake_client


def test_generator_raises_without_api_key(monkeypatch):
    # import first (module-level load_dotenv() may populate os.environ from
    # the real .env on first import) — the key check happens in __post_init__
    # at construction time, not import time, so delenv AFTER import is what
    # actually exercises the "missing key" path.
    from compiler.llm import openai_client

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        openai_client.OpenAIGenerator()


def test_generator_with_candidates_uses_context_prompt(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key-for-testing")
    fake_cls, fake_client = _make_fake_openai_module("the answer")

    with patch("openai.OpenAI", fake_cls):
        from compiler.llm.openai_client import OpenAIGenerator

        gen = OpenAIGenerator()
        result = gen("what color?", ["the sky was violet"])

    assert result == "the answer"
    call_kwargs = fake_client.chat.completions.create.call_args.kwargs
    assert "the sky was violet" in call_kwargs["messages"][0]["content"]


def test_generator_without_candidates_uses_no_context_prompt(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key-for-testing")
    fake_cls, fake_client = _make_fake_openai_module("4")

    with patch("openai.OpenAI", fake_cls):
        from compiler.llm.openai_client import OpenAIGenerator

        gen = OpenAIGenerator()
        result = gen("what is 2+2?", None)

    assert result == "4"
    call_kwargs = fake_client.chat.completions.create.call_args.kwargs
    assert "no additional context" in call_kwargs["messages"][0]["content"]


def test_judge_parses_integer_score_to_unit_interval(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key-for-testing")
    fake_cls, fake_client = _make_fake_openai_module("7")

    with patch("openai.OpenAI", fake_cls):
        from compiler.llm.openai_client import OpenAIJudge

        judge = OpenAIJudge()
        score = judge("some candidate answer", "some reference answer")

    assert score == 0.7


def test_judge_clamps_out_of_range_scores(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key-for-testing")
    fake_cls, fake_client = _make_fake_openai_module("15")  # model misbehaves, out of 0-10 range

    with patch("openai.OpenAI", fake_cls):
        from compiler.llm.openai_client import OpenAIJudge

        judge = OpenAIJudge()
        score = judge("a", "b")

    assert score == 1.0


def test_judge_raises_on_unparseable_response(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key-for-testing")
    fake_cls, fake_client = _make_fake_openai_module("I refuse to answer that.")

    with patch("openai.OpenAI", fake_cls):
        from compiler.llm.openai_client import OpenAIJudge

        judge = OpenAIJudge()
        with pytest.raises(ValueError):
            judge("a", "b")
