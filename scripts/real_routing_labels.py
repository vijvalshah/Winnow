"""Real counterfactual routing labels (DESIGN.md §7.2, S2') using the real
OpenAI generation model, on synthetic triples — chosen over MeetingBank
because MeetingBank has no natural retrieval-necessity question (it's
single-corpus summarization; see compiler/data/adapters/meetingbank.py's
own comment on this limitation). Synthetic triples ask general programming
questions (e.g. "what does print do in Python?") that a real LLM likely
already knows — a genuinely interesting test of whether real counterfactual
labeling agrees with the synthetic generator's ASSUMED ~15% skip rate
(synthetic.py bakes that number in arbitrarily; this checks it against
reality).
"""

from __future__ import annotations

from compiler.data.adapters.synthetic import generate
from compiler.data.teacher_routing import label_dataset, measure_skip_base_rate
from compiler.llm.openai_client import OpenAIGenerator
from compiler.reward.metrics import token_f1


def main() -> int:
    triples = generate(n=15, seed=7)
    generator = OpenAIGenerator(max_tokens=60)

    print(f"Labeling {len(triples)} synthetic triples via real counterfactual generation...\n")
    labels = label_dataset(triples, generate_fn=generator, score_fn=token_f1, tolerance=0.15)

    for triple, label in zip(triples, labels):
        print(
            f"{triple.id}: necessary={label.retrieval_was_necessary}  "
            f"with={label.with_candidates_score:.2f}  without={label.without_candidates_score:.2f}  "
            f"query={triple.query!r}"
        )

    real_rate = measure_skip_base_rate(labels)
    synthetic_assumed_rate = sum(
        1 for t in triples if not t.routing_observed.retrieval_was_necessary
    ) / len(triples)

    print(f"\nReal (LLM-measured) skip base rate:      {real_rate:.2f}")
    print(f"Synthetic generator's assumed skip rate: {synthetic_assumed_rate:.2f}")
    print(
        "\nIf these disagree substantially, it means synthetic.py's baked-in "
        "~15% skip assumption doesn't reflect what a real LLM actually needs — "
        "worth knowing before using synthetic data as a stand-in for real skip-rate "
        "gate checks (DESIGN.md §14 M2)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
