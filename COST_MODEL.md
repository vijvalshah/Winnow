# M-1 — Cost Model (§11)

Populated per DESIGN.md §11 / [R-23], before any code is written. Goal: a break-even query volume, and its sensitivity to the retrieval-skip rate `s`. If break-even exceeds realistic enterprise deployment volume, reposition the project as a quality play, not a cost play, before building anything.

## Inputs

**Token pricing** (Claude API, as of 2026-08-01 — see `shared/models.md`):

| Model | Input $/MTok | Output $/MTok |
|---|---|---|
| Claude Sonnet 5 (target/deployment model, assumed) | $3.00 (intro $2.00 through 2026-08-31) | $15.00 (intro $10.00) |
| Claude Haiku 4.5 (candidate for `C_extract`, teacher labeling) | $1.00 | $5.00 |
| Claude Opus 4.8 (candidate training surrogate reward / teacher) | $5.00 | $25.00 |

Using **post-intro Sonnet 5 pricing** ($3/$15) for conservatism — the intro rate makes the compiler look artificially better and expires 2026-08-31, inside this project's likely timeline.

**Prompt sizes** — assumed from agent-memory benchmark shape (LoCoMo/LongMemEval sit in the 2–10K retrieved-token range per turn; MeetingBank transcripts run larger). Placeholder until M0 measures real `T_full` on the actual benchmark:

- `T_full` (uncompressed prompt: retrieved context + conversation) ≈ **6,000 tokens**
- `ρ` (target retention rate) ≈ 0.4 → `T_comp` ≈ **2,400 tokens** (2.5× compression, inside the ~2-3× defensible claim in §2.3)
- `T_out` (response) ≈ **300 tokens**, held equal across baseline and ours (not a compiler input)

**Mem0-style baseline** (§11.1):
- `C_extract`: one Haiku 4.5 call per write, ~800 in / ~150 out tokens → `(800×$1 + 150×$5)/1e6` = **$0.00155/write**
- `W/Q` (writes per query): assume **0.3** (not every query triggers a write; conversational turns often don't)
- `C_vecdb`: amortized vector-DB cost per query — assume **$0.0001/query** (managed pgvector/Pinecone at moderate scale; highly deployment-specific)

**Ours** (§11.2):
- `C_enc`: two forward passes of a ~150M-param bidirectional encoder. On CPU, a 150M-param encoder over ~6K input tokens runs in the tens-of-ms range per pass; call it **50ms × 2 passes**. At a blended CPU-inference cost of ~$0.05/hour (spot/on-demand small instance, amortized): `(100ms/3600s) × $0.05` ≈ **$0.0000014/query** — effectively negligible, confirming §11.3's claimed asymmetry.
- `C_train`: one-time. Assume 3 days on a single A100 (~$2/hr cloud) for S1–S5 ≈ 72hr × $2 = **$144**, amortized over `Q_total`.
- `C_retrieval`: cost of one retrieval call the routing head might skip — vector-DB query + reranker, assume **$0.0005/call** (dominated by reranker if used; pure ANN lookup would be cheaper).
- `s`: retrieval-skip rate achieved by the routing head — **unmeasured**, this is Hypothesis 3's output. Sweep it (below).

## Break-even (§11.3)

```
p_in·(T_full − T_comp) + (W/Q)·C_extract + s·C_retrieval  >  C_enc + C_train/Q_total
```

Per-query savings from compression alone (token delta, ignoring routing):
```
$3/1e6 × (6000 − 2400) = $0.0108/query   (input-side savings)
```
Plus the eliminated per-write extraction call:
```
0.3 × $0.00155 = $0.000465/query
```
Plus retrieval-skip savings, scaled by `s`:
```
s × $0.0005/query
```

Total LHS (savings per query) ≈ `0.0108 + 0.000465 + 0.0005s` = **`0.011265 + 0.0005s`**

RHS (cost per query) ≈ `C_enc + C_train/Q_total` ≈ `0.0000014 + 144/Q_total`

Break-even: `Q_total` where `0.011265 + 0.0005s ≥ 144/Q_total`, i.e.

```
Q_total ≥ 144 / (0.011265 + 0.0005s)
```

| `s` (skip rate) | Break-even `Q_total` |
|---|---|
| 0 (routing head does nothing) | ≈ 12,780 queries |
| 0.2 | ≈ 12,530 queries |
| 0.5 | ≈ 12,180 queries |
| 1.0 (never retrieves) | ≈ 11,630 queries |

## Conclusion

**Break-even lands around 12,000–13,000 lifetime queries against the training investment**, and `s` barely moves this — token-compression savings dominate the break-even math by roughly 20:1 over retrieval-skip savings at these assumed prices, because the assumed per-retrieval-call cost ($0.0005) is small relative to the token-price delta on a 6K-token prompt. **This is the opposite of what §6.5/[R-24] implies should motivate `λ_ret`** — if this holds up under real measurement, retrieval-call cost is not the economically dominant term, and the "replaces RAG" claim (§2.2) should lean on latency/architecture-simplicity framing more than on the cost model, since token savings alone clear break-even almost as fast without a routing head at all.

12,000 queries is trivially low for any real deployment (a single mid-size enterprise integration clears this in days), so **the economic thesis passes the M-1 gate** — proceed to M0. But two things need real measurement before this is trustworthy, not assumed:

1. **`T_full` and `ρ` must come from the actual target benchmark**, not this placeholder. If real retrieved-context prompts run 20K+ tokens (plausible for LongMemEval-style long-horizon memory), per-query savings scale up further and break-even drops even lower — favorable. If prompts are much shorter, the reverse.
2. **`C_retrieval` is a rough guess.** If real reranker/vector-DB costs are 10-50× higher (some hosted rerankers charge per-call at $0.01-0.05), routing-skip savings become the dominant term and `λ_ret` (§6.5/[R-24]) should be derived from that real number, not this placeholder — this is exactly the swing case [R-24] flags.

**Action before M0:** re-run this sheet with `T_full`/`ρ` measured from the actual LoCoMo/LongMemEval/MeetingBank data once the adapters exist (M0), and with a real quote for whatever retriever/reranker stack the deployment target uses.
