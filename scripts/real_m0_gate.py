"""Full M0 gate (DESIGN.md §14): "LLMLingua-2 numbers reproduce on
MeetingBank." Unlike scripts/m0_gate_check.py (wiring only), this actually
generates from a real LLM at both the original and compressed prompt and
scores BLEU against the reference summary — the real comparison the gate
requires, now that a real generation model (OpenAI, per user's choice) is
wired in.

Small-scale by design (5 short transcripts): this is a validation run, not
a benchmark reproduction — a faithful reproduction of TACO-RL's published
numbers needs the full MeetingBank test split and their exact rate/model
config. This checks the SAME MECHANISM: does compression preserve enough
signal that BLEU at 2-3x compression stays reasonably close to the
uncompressed baseline, on real data, with a real model.
"""

from __future__ import annotations

from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

from compiler.data.adapters import meetingbank
from compiler.eval.baselines.llmlingua2 import LLMLingua2Baseline
from compiler.llm.openai_client import OpenAIGenerator

SUMMARIZE_INSTRUCTION = meetingbank.SUMMARIZE_INSTRUCTION
SMOOTHING = SmoothingFunction().method1


def bleu(candidate: str, reference: str) -> float:
    cand_tokens = candidate.lower().split()
    ref_tokens = reference.lower().split()
    if not cand_tokens or not ref_tokens:
        return 0.0
    return sentence_bleu([ref_tokens], cand_tokens, smoothing_function=SMOOTHING)


def main() -> int:
    print("Loading MeetingBank sample, filtering to short transcripts (<= 1500 chars)...")
    triples = meetingbank.load(split="train", limit=60)
    short_triples = [t for t in triples if len(" ".join(t.candidates)) <= 1500][:5]
    print(f"Selected {len(short_triples)} short transcripts out of {len(triples)} loaded.\n")

    baseline = LLMLingua2Baseline()
    generator = OpenAIGenerator(max_tokens=150)

    original_scores = []
    compressed_scores = []

    for t in short_triples:
        full_text = " ".join(t.candidates)
        compressed = baseline.compress(full_text, rate=0.4)

        original_summary = generator(SUMMARIZE_INSTRUCTION, [full_text])
        compressed_summary = generator(SUMMARIZE_INSTRUCTION, [compressed.compressed_prompt])

        original_bleu = bleu(original_summary, t.accepted)
        compressed_bleu = bleu(compressed_summary, t.accepted)
        original_scores.append(original_bleu)
        compressed_scores.append(compressed_bleu)

        print(f"{t.id} (rate={compressed.compression_ratio:.2f}x):")
        print(f"  reference:  {t.accepted[:120]}")
        print(f"  original ->  BLEU={original_bleu:.3f}  {original_summary[:120]}")
        print(f"  compressed-> BLEU={compressed_bleu:.3f}  {compressed_summary[:120]}")
        print()

    mean_original = sum(original_scores) / len(original_scores)
    mean_compressed = sum(compressed_scores) / len(compressed_scores)
    retention_pct = (mean_compressed / mean_original * 100) if mean_original > 0 else float("nan")

    print("=" * 60)
    print(f"Mean BLEU, uncompressed prompt:  {mean_original:.3f}")
    print(f"Mean BLEU, ~2.5x compressed:      {mean_compressed:.3f}")
    print(f"Compressed retains {retention_pct:.1f}% of uncompressed BLEU")
    print(
        "\nDESIGN.md §2.3 defensible claim: LLMLingua-2-style compression should "
        "stay reasonably close to uncompressed quality at ~2-3x. This is a 5-example "
        "check, not a benchmark reproduction — read it as a sanity check on the "
        "mechanism, not a paper-grade result."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
