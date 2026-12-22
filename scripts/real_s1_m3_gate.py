"""M3 gate (DESIGN.md §14): "match LLMLingua-2 at 2x [compression]." First
time this project has trained S1 on REAL teacher labels (openai_labels,
not the heuristic stand-in) and scored the result with real generation +
real BLEU against a real baseline, on real MeetingBank data.

Small scale (8 train / 4 held-out eval) by design — same caveat as
real_m0_gate.py: this is a real sanity check on the mechanism, not a
benchmark-grade reproduction.
"""

from __future__ import annotations

import torch
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

from compiler.data.adapters import meetingbank
from compiler.data.teacher_retention import openai_labels, span_labels_to_token_labels
from compiler.encoder.backbone import Backbone
from compiler.encoder.retention import RetentionHead
from compiler.eval.baselines.llmlingua2 import LLMLingua2Baseline
from compiler.llm.openai_client import OpenAIGenerator
from compiler.train.s1_retention import S1Config, S1Example, S1Trainer

SMOOTHING = SmoothingFunction().method1
SUMMARIZE_INSTRUCTION = meetingbank.SUMMARIZE_INSTRUCTION
RHO = 0.4  # ~2.5x target, matches DESIGN.md §2.3 and real_m0_gate.py


def bleu(candidate: str, reference: str) -> float:
    cand_tokens = candidate.lower().split()
    ref_tokens = reference.lower().split()
    if not cand_tokens or not ref_tokens:
        return 0.0
    return sentence_bleu([ref_tokens], cand_tokens, smoothing_function=SMOOTHING)


def build_s1_example(backbone: Backbone, triple) -> S1Example:
    full_text = triple.query + " " + " ".join(triple.candidates)
    span_labels = openai_labels(triple)  # real teacher, not heuristic_labels
    enc = backbone.tokenizer(full_text, return_offsets_mapping=True, truncation=True, max_length=512)
    token_labels = span_labels_to_token_labels(span_labels, triple.candidates, full_text, enc["offset_mapping"])
    return S1Example(text=full_text, labels=token_labels)


def compress_with_retention(backbone: Backbone, retention: RetentionHead, full_text: str, rho: float) -> str:
    with torch.no_grad():
        batch = backbone.encode_eval([full_text])
        kept_indices = retention.select(batch.hidden_states, batch.attention_mask, rho=rho)[0]
    offsets = batch.offsets[0]
    kept_spans = [offsets[i] for i in kept_indices if offsets[i][0] != offsets[i][1]]
    return "".join(full_text[s:e] + " " for s, e in kept_spans).strip()


def main() -> int:
    print("Loading MeetingBank sample, filtering to short, multi-chunk transcripts (<= 1500 chars, >1 span)...")
    triples = meetingbank.load(split="train", limit=1500)
    # Single-chunk transcripts confuse the teacher-labeling prompt (there's
    # nothing to distinguish "load-bearing" from — observed live: gpt-4o-mini
    # returned an unrelated label count for a 1-candidate triple). Filtering
    # to >1 chunk is also the right scope for retention supervision anyway.
    short = [t for t in triples if len(" ".join(t.candidates)) <= 1500 and len(t.candidates) > 1]
    train_triples, eval_triples = short[:40], short[40:60]
    print(f"Train: {len(train_triples)}  Eval (held out): {len(eval_triples)}\n")

    backbone = Backbone(device="cpu")
    retention = RetentionHead(hidden_size=backbone.hidden_size)
    generator = OpenAIGenerator(max_tokens=150)

    print("Building real teacher retention labels (openai_labels) for training set...")
    examples = []
    for t in train_triples:
        try:
            examples.append(build_s1_example(backbone, t))
        except ValueError as e:
            print(f"  SKIPPING {t.id}: {e}")
    if not examples:
        print("FAIL: no usable teacher labels were produced.")
        return 1

    print("Training S1 (frozen backbone) on real teacher labels...")
    trainer = S1Trainer(backbone, retention, S1Config(epochs=10, batch_size=4, train_backbone=False))
    losses = trainer.fit(examples)
    print(f"loss[0]={losses[0]:.4f}  loss[-1]={losses[-1]:.4f}\n")

    baseline = LLMLingua2Baseline()

    print("Evaluating on held-out transcripts: uncompressed vs LLMLingua-2 vs our trained S1...\n")
    scores = {"uncompressed": [], "llmlingua2": [], "our_s1": []}
    ratios = {"llmlingua2": [], "our_s1": []}

    for t in eval_triples:
        full_text = " ".join(t.candidates)

        ll2 = baseline.compress(full_text, rate=RHO)
        our_compressed = compress_with_retention(backbone, retention, full_text, RHO)
        our_ratio = len(full_text.split()) / max(1, len(our_compressed.split()))

        uncompressed_summary = generator(SUMMARIZE_INSTRUCTION, [full_text])
        ll2_summary = generator(SUMMARIZE_INSTRUCTION, [ll2.compressed_prompt])
        our_summary = generator(SUMMARIZE_INSTRUCTION, [our_compressed])

        s_unc = bleu(uncompressed_summary, t.accepted)
        s_ll2 = bleu(ll2_summary, t.accepted)
        s_our = bleu(our_summary, t.accepted)

        scores["uncompressed"].append(s_unc)
        scores["llmlingua2"].append(s_ll2)
        scores["our_s1"].append(s_our)
        ratios["llmlingua2"].append(ll2.compression_ratio)
        ratios["our_s1"].append(our_ratio)

        print(f"{t.id}:")
        print(f"  uncompressed  BLEU={s_unc:.3f}")
        print(f"  LLMLingua-2   BLEU={s_ll2:.3f}  ({ll2.compression_ratio:.2f}x)")
        print(f"  our S1        BLEU={s_our:.3f}  ({our_ratio:.2f}x)")
        print()

    def mean(xs):
        return sum(xs) / len(xs) if xs else float("nan")

    print("=" * 60)
    print(f"Mean BLEU  uncompressed: {mean(scores['uncompressed']):.3f}")
    print(f"Mean BLEU  LLMLingua-2:  {mean(scores['llmlingua2']):.3f}  (avg {mean(ratios['llmlingua2']):.2f}x)")
    print(f"Mean BLEU  our S1:       {mean(scores['our_s1']):.3f}  (avg {mean(ratios['our_s1']):.2f}x)")
    print(
        "\nM3 gate (DESIGN.md §14): 'match LLMLingua-2 at 2x'. This is a 4-example "
        "check with a from-scratch retention head trained on 8 real-teacher-labeled "
        "examples (vs. LLMLingua-2's full training run) — read the comparison as a "
        "directional signal, not a definitive pass/fail."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
