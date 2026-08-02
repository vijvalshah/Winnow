"""M0 gate check (DESIGN.md §14): confirm the harness is wired correctly by
running the real LLMLingua-2 baseline over real MeetingBank transcripts.

This is a WIRING check, not the full M0 gate. The full gate ("LLMLingua-2
numbers reproduce on MeetingBank") means matching the TACO-RL paper's
BLEU-at-fixed-compression-rate numbers, which additionally requires
generating from a target LLM at both the original and compressed prompt and
scoring BLEU against a reference — that needs a generation model wired into
eval.harness, which isn't built yet. This script verifies the pieces that
exist compose correctly: real data in, real LLMLingua-2 compression, real
token counts out.
"""

from __future__ import annotations

import sys

from compiler.data.adapters import meetingbank
from compiler.eval.baselines.llmlingua2 import LLMLingua2Baseline


def main() -> int:
    print("Loading MeetingBank sample (limit=3)...")
    triples = meetingbank.load(split="train", limit=3)
    if not triples:
        print("FAIL: no triples loaded from MeetingBank adapter", file=sys.stderr)
        return 1
    print(f"Loaded {len(triples)} triples.")
    for t in triples:
        print(f"  {t.id}: {len(t.candidates)} candidate chunks, "
              f"accepted summary length {len(t.accepted)} chars")

    print("\nLoading LLMLingua-2 baseline (microsoft/llmlingua-2-xlm-roberta-large-meetingbank)...")
    baseline = LLMLingua2Baseline()

    print("\nCompressing each transcript at rho=0.4 (2.5x target, matches DESIGN.md §2.3)...")
    for t in triples:
        full_text = " ".join(t.candidates)
        result = baseline.compress(full_text, rate=0.4)
        print(
            f"  {t.id}: {result.origin_tokens} -> {result.compressed_tokens} tokens "
            f"({result.compression_ratio:.2f}x)"
        )
        if result.compressed_tokens >= result.origin_tokens:
            print(f"FAIL: {t.id} did not compress", file=sys.stderr)
            return 1

    print("\nM0 wiring check PASSED: MeetingBank adapter -> LLMLingua-2 baseline is functional.")
    print(
        "REMAINING for the full M0 gate: wire a generation model into eval.harness and "
        "compare BLEU-at-fixed-rate against the published TACO-RL/LLMLingua-2 MeetingBank "
        "numbers (>14% BLEU at 2x rising to 45% at 6x, per DESIGN.md §4.1)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
