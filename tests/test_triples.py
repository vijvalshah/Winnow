import pytest

from compiler.data.triples import Triple, read_jsonl, write_jsonl


def make_triple(**overrides):
    defaults = dict(
        id="t1",
        query="what is x?",
        candidates=["a", "b"],
        accepted="x is a thing",
        source="test",
    )
    defaults.update(overrides)
    return Triple(**defaults)


def test_validate_ok():
    make_triple().validate()


def test_validate_rejects_empty_query():
    with pytest.raises(ValueError):
        make_triple(query="").validate()


def test_validate_rejects_empty_accepted():
    with pytest.raises(ValueError):
        make_triple(accepted="").validate()


def test_roundtrip_jsonl(tmp_path):
    triples = [make_triple(id=f"t{i}") for i in range(3)]
    path = tmp_path / "triples.jsonl"
    write_jsonl(triples, str(path))
    loaded = list(read_jsonl(str(path)))
    assert len(loaded) == 3
    assert loaded[0].id == "t0"
    assert loaded[0].query == "what is x?"
