from compiler.data.adapters.synthetic import generate


def test_generate_produces_valid_triples():
    triples = generate(n=10, seed=1)
    assert len(triples) == 10
    for t in triples:
        t.validate()
        assert t.source == "synthetic"
        assert len(t.candidates) >= 1


def test_generate_deterministic_with_seed():
    a = generate(n=5, seed=42)
    b = generate(n=5, seed=42)
    assert [t.query for t in a] == [t.query for t in b]
    assert [t.accepted for t in a] == [t.accepted for t in b]
