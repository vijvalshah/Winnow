"""End-to-end smoke test: synthetic data -> S1 retention training -> compile()
-> reward scoring against synthetic accepted answers.

Not a milestone gate — this is a "do the pieces actually compose" check,
using the heuristic teacher (not the real Claude-based teacher_retention.py
path) and untrained routing/codebook heads. Real training (S1-S5) needs
real teacher labels and a lot more data; see DESIGN.md §8 and §14.
"""

from __future__ import annotations

from compiler.codebook.render import FixedFragmentRenderer
from compiler.codebook.store import CodeStore
from compiler.codebook.vq import VectorQuantizer
from compiler.data.adapters.synthetic import generate
from compiler.data.teacher_retention import heuristic_labels
from compiler.encoder.backbone import Backbone
from compiler.encoder.retention import RetentionHead
from compiler.encoder.routing import RoutingHead, build_action_space
from compiler.reward.metrics import token_f1
from compiler.serve.api import Compiler
from compiler.train.s1_retention import S1Config, S1Example, S1Trainer


class SyntheticRetriever:
    """Stands in for the external retriever — returns the triple's own
    candidate spans, since the synthetic generator already built those as
    "what a retriever would have returned" (compiler/data/adapters/synthetic.py).
    """

    def __init__(self, candidates_by_query: dict[str, list[str]]):
        self.candidates_by_query = candidates_by_query

    def retrieve(self, query, corpora, k, tool):
        return self.candidates_by_query.get(query, [])


def main() -> int:
    print("1. Generating synthetic triples...")
    triples = generate(n=40, seed=0)
    print(f"   {len(triples)} triples generated.")

    print("\n2. Building backbone + heads...")
    backbone = Backbone(device="cpu")
    action_space = build_action_space(corpora_universe=["synthetic"])
    routing = RoutingHead(hidden_size=backbone.hidden_size, action_space=action_space)
    retention = RetentionHead(hidden_size=backbone.hidden_size)
    vq = VectorQuantizer(num_codes=8, code_dim=backbone.hidden_size)
    store = CodeStore(vq)
    renderer = FixedFragmentRenderer(num_codes=8)

    print("\n3. Building S1 teacher labels (heuristic stand-in — see [R-9])...")
    s1_examples = []
    for t in triples:
        full_text = t.query + " " + " ".join(t.candidates)
        enc = backbone.tokenizer(full_text, return_offsets_mapping=True, truncation=True, max_length=512)
        offsets = enc["offset_mapping"]
        labels = heuristic_labels(full_text, t.accepted, offsets)
        s1_examples.append(S1Example(text=full_text, labels=labels))

    print("\n4. Training S1 retention head (frozen backbone, 3 epochs)...")
    trainer = S1Trainer(backbone, retention, S1Config(epochs=3, batch_size=8, train_backbone=False))
    losses = trainer.fit(s1_examples)
    print(f"   loss[0]={losses[0]:.4f}  loss[-1]={losses[-1]:.4f}")
    if losses[-1] >= losses[0]:
        print("   WARNING: loss did not decrease — check teacher label quality ([R-9]).")

    print("\n5. Running compile() over held-out queries with the trained retention head...")
    compiler = Compiler(backbone, routing, retention, vq, store, renderer)
    candidates_by_query = {t.query: t.candidates for t in triples}
    retriever = SyntheticRetriever(candidates_by_query)

    scores = []
    for t in triples[:10]:
        compiled = compiler.compile(t.query, user_id=t.user_id, retriever=retriever, budget=0.4)
        # We don't have a frozen target LLM wired in yet (no API key assumed) —
        # score the COMPILED PROMPT directly against the accepted answer as a
        # cheap proxy for "did retention keep the load-bearing content".
        score = token_f1(compiled.prompt, t.accepted)
        scores.append(score)
        print(
            f"   {t.id}: retention={compiled.stats.achieved_retention:.2f} "
            f"skip={compiled.routing.skip} token_f1(prompt, accepted)={score:.2f}"
        )

    mean_score = sum(scores) / len(scores)
    print(f"\nMean token_f1(compiled prompt, accepted answer) over 10 examples: {mean_score:.3f}")
    print(
        "\nThis is a WIRING smoke test, not a quality result — the retention head trained "
        "on ~40 heuristically-labeled synthetic examples is not expected to be good. It "
        "confirms: synthetic data -> teacher labels -> S1 training -> compile() -> scoring "
        "all compose without shape/type errors."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
