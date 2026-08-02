# Personalization Compiler

**A learned policy layer that decides what to retrieve, what to keep, and what to inject — so RAG's dumb "always retrieve, always concatenate" pipeline and per-role fine-tuning stop being the default way to build agents.**

> Status: **research preview, Phase 1, hypotheses under active test.** Not a finished result — a working mechanism with real experiments, some of which have already come back negative at small scale. See [Real results so far](#real-results-so-far-not-just-the-pitch) before you believe the pitch below. That honesty is the point, not a caveat to skim past.

---

## The idea

Every RAG pipeline retrieves the same way regardless of whether retrieval is needed, and every "make the agent sound like our brand / follow our SOP / remember this user's preferences" problem gets solved with either a bespoke fine-tune or a pile of prompt-engineering duct tape. Both are the wrong default.

This project trains three small heads over one shared encoder — **no generation, ever** — that sit between a query and a frozen target LLM:

```
   query, user, history                     shared encoder trunk                     any LLM
  ┌──────────────────┐   ┌───────────────────────────────────────┐   ┌──────────────────────┐
  │ what do you want │──▶│ routing   → retrieve? from where? how │──▶│ Claude / GPT / open-  │
  │ who's asking     │   │ retention → which spans survive       │   │ weight model, via a   │
  │ what have they    │   │ codebook  → which learned preference  │   │ plain inference API   │
  │ told us before    │   │            codes apply                │   │ or (Phase 2) KV cache │
  └──────────────────┘   └───────────────────────────────────────┘   └──────────────────────┘
```

- **Routing** decides *whether to retrieve at all* — and can learn that a query needs nothing beyond what the codebook already encodes. That's the part that makes "replaces RAG" a measurable claim (retrieval-call reduction at matched quality) instead of a slogan.
- **Retention** replaces "concatenate the top-k chunks" with a trained keep/drop classifier — LLMLingua-2-style compression, but optimized against what the user actually accepted, not against reproducing the uncompressed prompt.
- **Codebook** replaces per-role/per-user fine-tuning with a small learned set of preference codes, looked up and rendered as text — no gradient updates at serving time, no adapter zoo.

None of the three heads generate language. They decide, select, and look up. That is what keeps the whole thing small, auditable, and incapable of hallucinating content that wasn't in the input or the codebook — and it's why it works through *any* inference API today (Phase 1, this repo) with a path to direct KV-cache injection for open-weight models later (Phase 2, deliberately not started yet — see [Roadmap](#roadmap)).

**The precise version of the claim**, not the slogan: replaces fine-tuning for behavior (persona, tone, format, role, bounded policy knowledge); replaces RAG's injection layer at ~2-3x compression; and *learns* to skip retrieval entirely on the subset of queries where it isn't needed — on any model, through any inference API, with the target model completely frozen. Full derivation and honest ceiling in [DESIGN.md §2](DESIGN.md).

## Why researchers might care

Three contributions, each mechanism-portable between the text backend (this repo) and a future KV backend:

1. **Objective: acceptance, not fidelity.** Prior compression work (TACO-RL, LLMLingua-2) optimizes reproducing the *uncompressed prompt's* output. That ceiling sits *below* what the user actually wanted — the full prompt was never optimal for a given user's preferences to begin with. We optimize against what was *accepted*, which has a ceiling above the uncompressed baseline instead of below it.
2. **Injection, not just pruning.** Token-pruning compressors can only delete — they structurally cannot add signal absent from the input. A VQ codebook can inject learned preference information the input never contained.
3. **A non-generative router.** Agentic-retrieval work (Search-R1 and similar) learns *when to retrieve* by RL-fine-tuning the generative agent model itself. We learn the same decision in a ~150M-parameter non-generative head, with the large model never touched.

Every claim above is a hypothesis this repo is instrumented to test, not an assumed result — see [DESIGN.md §3](DESIGN.md) for the formal statements and [STATUS.md](STATUS.md) for what's actually been measured so far (spoiler: mixed, and reported that way on purpose).

## Why developers might care

- **Works with what you already have.** The output of `compile()` is a plain prompt string — point it at Claude, OpenAI, or a self-hosted model. No new inference stack, no vector DB migration, no re-architecting your agent.
- **Auditable by construction.** Every response carries the routing decision, the codes that fired, and the retained spans — not a black box, which matters the moment a regulated customer asks "why did the agent say that."
- **Small enough to actually run.** The whole policy layer is one ~150M-param encoder plus three thin heads — CPU-viable, not another multi-billion-parameter dependency to host.
- **You can watch it being built.** Every experiment in this repo runs against real data with a real model, including the ones that didn't work yet. [STATUS.md](STATUS.md) is the changelog of what's actually true right now, not a marketing page.

## Quickstart

```bash
# 1. Isolated env — nothing touches system Python
conda env create -f environment.yml
conda activate compiler-rag

# 2. Real generation model — put your key in .env (gitignored, never commit it)
echo "OPENAI_API_KEY=sk-..." > .env

# 3. Prove it to yourself
pytest -q                                     # 104 tests, all real modules, ~70s
PYTHONPATH=. python scripts/m0_gate_check.py  # real MeetingBank data + real LLMLingua-2 baseline
PYTHONPATH=. python scripts/e2e_smoke.py       # full synthetic pipeline, start to finish
```

See [README setup section](#environment-details) for the full command reference, and [STATUS.md](STATUS.md) for what each `scripts/real_*.py` experiment actually found when run against real data.

## Real results so far — not just the pitch

Selectively quoting only the wins is how research repos lose researchers' trust. Here's what's actually been measured, in order:

- **M0 (baseline wiring):** ✅ real MeetingBank transcripts through the real published LLMLingua-2 model compress at 2.4-2.6x, matching the design target.
- **M0 (real quality gate):** ⚠️ real BLEU, real generation — compressed prompts retain ~54% of uncompressed BLEU, below LLMLingua-2's published numbers. Unresolved; likely eval-protocol mismatch, not a broken mechanism. Full writeup in STATUS.md.
- **Reward-metric choice:** 🐛→✅ found, on real data, that two plausible metrics (`token_f1`, `embedding_cosine`) gave *opposite* answers (skip-rate 0.00 vs 0.80) to the same routing question. Traced it to a broken synthetic dataset (queries any LLM already knew), fixed at the source, verified the fix with a third metric.
- **M3 (retention head matches LLMLingua-2 at 2x):** ❌ failed at n=8 real examples (0.005 vs 0.049 mean BLEU) — expected at this scale; passing this needs real training data at real volume, which is a budget decision, not a design fix.
- **M5 / Hypothesis 1 (acceptance reward beats fidelity reward):** ❌ did not win on a real n=4 run, after a first attempt that silently collapsed and had to be re-tuned. The mechanism works (both policies trained genuinely and differently under the two rewards); which reward wins at real scale is still open.

None of this is a reason to stop. It's the actual shape of doing this research honestly: small-scale real experiments surface real bugs (the metric flip, the RL hyperparameter collapse) faster than any amount of unit testing on synthetic data would have, and both are now fixed or understood. Full detail, every number, every caveat: **[STATUS.md](STATUS.md)**.

## Roadmap

Milestone ladder from [DESIGN.md §14](DESIGN.md), current position marked:

| # | Milestone | Status |
|---|---|---|
| M-1 | Cost model populated with real pricing | ✅ |
| M0 | Env, adapters, baseline reproduction | ⚠️ wiring done, quality gate open |
| M1-M2 | Teacher labels, routing labels | ⚠️ real pipelines built, data quality bugs found & fixed |
| M3 | Retention head matches LLMLingua-2 at 2x | ❌ open — needs more real training data |
| M4 | Reproduce TACO-RL (fidelity reward) | ⚠️ mechanism validated on real data |
| M5 | **Acceptance reward beats fidelity (Hypothesis 1)** | ❌ open — real negative result at n=4, underpowered |
| M6-M7 | Codebook, routing, cost-aware joint training | mechanism built, not run to scale |
| M8-M11 | Transfer validation, integration surface (proxy/SDK), commercial comparison, writeup | not started |
| M12 | Phase 1.5 — compressed multi-agent handoff | gated behind M10 |
| M13+ | **Phase 2 — KV-cache backend for open-weight models** | gated behind M10, deliberately not started |

Building Phase 2 before Phase 1's hypotheses are actually settled is exactly the trap [DESIGN.md §5.1](DESIGN.md) warns about ("building both at once is how this becomes an 18-month project with no numbers") — so it stays gated until the numbers above are real.

## Environment details

Isolated conda env (`compiler-rag`, Python 3.11) — nothing installed into system/base Python.

```bash
# Set up on a new machine
conda env create -f environment.yml
# or from scratch:
conda create -n compiler-rag python=3.11 -y && conda activate compiler-rag && pip install -r requirements.txt

# Run everything
conda activate compiler-rag
pytest -q
PYTHONPATH=. python scripts/m0_gate_check.py
PYTHONPATH=. python scripts/e2e_smoke.py

# Remove everything cleanly
conda env remove -n compiler-rag
rm -rf ~/.cache/huggingface  # only if nothing else on the machine uses HF models/datasets
```

## Layout

- [`DESIGN.md`](DESIGN.md) — the full research spec: architecture, math, hypotheses, milestone ladder, open research questions ([R-n] tags).
- [`COST_MODEL.md`](COST_MODEL.md) — the M-1 economic gate, populated with real token pricing.
- [`STATUS.md`](STATUS.md) — the real, current, occasionally-uncomfortable truth about what's built, tested, and measured.
- `compiler/` — the package: `data/`, `encoder/`, `codebook/`, `reward/`, `train/`, `eval/`, `serve/`, `online/`, `llm/`.
- `tests/` — 104 tests covering every module, real models where it matters (no mocked encoder, no faked compression ratios).
- `scripts/` — runnable experiments, including the ones with disappointing results. Nothing is hidden because it didn't work yet.

## Contributing

The most valuable contribution right now is more real data and more real compute against M3 and M5 — both failed for sample-size reasons, not architectural ones, per STATUS.md. If you want to help settle Hypothesis 1 for real, start there.
