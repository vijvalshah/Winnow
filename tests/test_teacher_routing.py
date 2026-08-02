from compiler.data.teacher_routing import label_triple, label_dataset, measure_skip_base_rate
from compiler.data.triples import Triple


def make_triple(id_):
    return Triple(id=id_, query="q", candidates=["c1", "c2"], accepted="the answer", source="test")


def test_label_triple_marks_necessary_when_without_is_worse():
    def generate_fn(query, candidates):
        return "the answer" if candidates else "wrong guess"

    def score_fn(answer, accepted):
        return 1.0 if answer == accepted else 0.0

    label = label_triple(make_triple("t1"), generate_fn, score_fn, tolerance=0.1)
    assert label.retrieval_was_necessary is True
    assert label.with_candidates_score == 1.0
    assert label.without_candidates_score == 0.0


def test_label_triple_marks_unnecessary_when_scores_close():
    def generate_fn(query, candidates):
        return "the answer"  # same regardless of candidates

    def score_fn(answer, accepted):
        return 1.0 if answer == accepted else 0.0

    label = label_triple(make_triple("t1"), generate_fn, score_fn, tolerance=0.1)
    assert label.retrieval_was_necessary is False


def test_measure_skip_base_rate():
    def generate_fn(query, candidates):
        return "the answer" if candidates else "wrong"

    def score_fn(answer, accepted):
        return 1.0 if answer == accepted else 0.0

    triples = [make_triple(f"t{i}") for i in range(10)]
    labels = label_dataset(triples, generate_fn, score_fn)
    assert measure_skip_base_rate(labels) == 0.0  # all "necessary" in this fixture


def test_measure_skip_base_rate_empty():
    assert measure_skip_base_rate([]) == 0.0
