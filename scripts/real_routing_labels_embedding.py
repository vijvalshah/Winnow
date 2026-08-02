"""Follow-up to scripts/real_routing_labels.py: reruns the same
counterfactual necessity labeling with `embedding_cosine` instead of
`token_f1` as the scoring metric, to check whether the metric choice
changes the measured skip rate — this is the reward_metric_variants
ablation ([R-5]) applied to a concrete, already-observed discrepancy
rather than left as a suggestion.
"""

from __future__ import annotations

from compiler.data.adapters.synthetic import generate
from compiler.data.teacher_routing import label_dataset, measure_skip_base_rate
from compiler.encoder.backbone import Backbone
from compiler.llm.openai_client import OpenAIGenerator
from compiler.reward.metrics import embedding_cosine


def main() -> int:
    triples = generate(n=15, seed=7)  # same seed as real_routing_labels.py — same triples
    generator = OpenAIGenerator(max_tokens=60)
    backbone = Backbone(device="cpu")

    def embed_fn(texts: list[str]) -> list[list[float]]:
        return backbone.encode_eval(texts).pooled.tolist()

    metric = embedding_cosine(embed_fn)

    print(f"Re-labeling the same {len(triples)} triples with embedding_cosine instead of token_f1...\n")
    labels = label_dataset(triples, generate_fn=generator, score_fn=metric, tolerance=0.05)

    for triple, label in zip(triples, labels):
        print(
            f"{triple.id}: necessary={label.retrieval_was_necessary}  "
            f"with={label.with_candidates_score:.3f}  without={label.without_candidates_score:.3f}  "
            f"query={triple.query!r}"
        )

    rate = measure_skip_base_rate(labels)
    print(f"\nembedding_cosine skip base rate: {rate:.2f}")
    print("(compare to token_f1's 0.00 from scripts/real_routing_labels.py on the same triples)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
