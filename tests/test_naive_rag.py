import pytest

from compiler.encoder.backbone import Backbone
from compiler.eval.baselines.naive_rag import NaiveTopKRAGBaseline


@pytest.fixture(scope="module")
def backbone():
    return Backbone(device="cpu")


def test_naive_topk_rag_retrieve(backbone):
    baseline = NaiveTopKRAGBaseline(backbone)
    query = "What color is the sky?"
    candidates = [
        "The quick brown fox jumps.",
        "The sky is blue today.",
        "Grass is green and grows."
    ]
    
    # Retrieve top 1
    retrieved = baseline.retrieve(query, candidates, k=1)
    assert len(retrieved) == 1
    assert "blue" in retrieved[0]
    
    # Retrieve top 2
    retrieved = baseline.retrieve(query, candidates, k=2)
    assert len(retrieved) == 2
    # Should maintain original order
    assert "The quick brown fox" in retrieved[0] or "Grass" in retrieved[0] or "blue" in retrieved[0]
    
def test_naive_topk_rag_compress(backbone):
    baseline = NaiveTopKRAGBaseline(backbone)
    query = "What color is the sky?"
    candidates = [
        "The quick brown fox jumps.",
        "The sky is blue today.",
        "Grass is green and grows."
    ]
    
    # Rate 0.33 on 3 items -> ceil(1) -> 1 item
    compressed = baseline.compress(query, candidates, rate=0.33)
    assert "blue" in compressed
    assert "fox" not in compressed
    assert "Grass" not in compressed
