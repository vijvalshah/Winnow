from compiler.eval.harness import run_harness


def test_run_harness_end_to_end_with_dummy_fns():
    examples = [("ex1", "what is x", "x is a thing"), ("ex2", "what is y", "y is a thing")]

    def compile_fn(query):
        return f"compiled({query})", {
            "tokens_in_prompt": 10,
            "tokens_in_completion": 5,
            "retrieval_calls_issued": 1,
            "retrieval_calls_skipped": 0,
            "achieved_retention": 0.4,
        }

    def generate_fn(prompt):
        return "a thing"

    def score_fn(output, accepted):
        return 1.0 if output in accepted else 0.0

    result = run_harness(examples, compile_fn, generate_fn, score_fn, requested_retention=0.4)
    assert len(result.records) == 2
    summary = result.summary()
    assert summary["n"] == 2
    assert summary["mean_task_metric"] == 1.0
    assert summary["total_retrieval_calls_issued"] == 2
    assert summary["mean_cost_usd"] > 0
