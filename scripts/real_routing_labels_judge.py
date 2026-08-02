"""Third run of the same 15 synthetic triples (same seed=7 as
scripts/real_routing_labels.py and real_routing_labels_embedding.py), this
time with OpenAIJudge — an LLM-as-judge metric scoring factual consistency
rather than text overlap or raw embedding distance. Resolves (or further
complicates) the token_f1 (0.00) vs embedding_cosine (0.80) disagreement.
"""

from __future__ import annotations

from compiler.data.adapters.synthetic import generate
from compiler.data.teacher_routing import label_dataset, measure_skip_base_rate
from compiler.llm.openai_client import OpenAIGenerator, OpenAIJudge


def main() -> int:
    triples = generate(n=15, seed=7)
    generator = OpenAIGenerator(max_tokens=60)
    judge = OpenAIJudge()

    print(f"Re-labeling the same {len(triples)} triples with OpenAIJudge (LLM-as-judge)...\n")
    labels = label_dataset(triples, generate_fn=generator, score_fn=judge, tolerance=0.15)

    for triple, label in zip(triples, labels):
        print(
            f"{triple.id}: necessary={label.retrieval_was_necessary}  "
            f"with={label.with_candidates_score:.2f}  without={label.without_candidates_score:.2f}  "
            f"query={triple.query!r}"
        )

    rate = measure_skip_base_rate(labels)
    print(f"\nOpenAIJudge skip base rate: {rate:.2f}")
    print("token_f1 gave 0.00, embedding_cosine gave 0.80 on these same triples.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
