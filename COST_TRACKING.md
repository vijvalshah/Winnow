# LLM API Cost Tracking

This document tracks the estimated OpenAI API costs incurred during the autonomous experiments, specifically focusing on the most API-heavy scripts like `scripts/real_m4_vs_m5.py`.

## 1. M4 vs M5 Routing Head Training (`scripts/real_m4_vs_m5.py`)

This script trains two distinct routing policies using GRPO on real generations. Here is the exact calculation of the number of LLM API calls and estimated tokens:

### API Call Breakdown
- **Pre-computation (y_orig)**: 16 triples $\times$ 1 call = **16 calls**
- **M4 (Fidelity Reward Training)**: 16 triples $\times$ 6 epochs $\times$ 8 actions (group size) = **768 calls**
- **M5 (Acceptance Reward Training)**: 16 triples $\times$ 6 epochs $\times$ 8 actions (group size) = **768 calls**
- **Evaluation (Post-training)**: 2 policies $\times$ 16 triples = **32 calls**

**Total API Calls for one run**: 1,584 calls

### Cost Estimation (gpt-4o-mini)
- **Inputs**: Max 1,200 characters of candidates $\approx$ 300 tokens per call.
- **Outputs**: Output summaries are capped at 150 tokens, averaging $\approx$ 100 tokens per call.
- **Total Tokens**: $\approx$ 475,200 input tokens, $\approx$ 158,400 output tokens.

**Pricing (`gpt-4o-mini`)**:
- $0.150 per 1M input tokens
- $0.60 per 1M output tokens

**Total Estimated Cost per run**:
- Input cost: 475,200 / 1,000,000 * \$0.150 = \$0.071
- Output cost: 158,400 / 1,000,000 * \$0.60 = \$0.095
- **Total Cost**: **~$0.166**

## 2. M3 Gate Scaling (`scripts/real_s1_m3_gate.py`)

This script builds real teacher labels using an LLM.

### API Call Breakdown
- **Label Generation**: 40 training triples $\times$ 1 call = **40 calls**
- **Evaluation**: 20 held-out triples $\times$ 3 variants (uncompressed, LLMLingua-2, S1) = **60 calls**

**Total API Calls for one run**: 100 calls

### Cost Estimation (gpt-4o-mini)
- **Inputs**: $\approx$ 400 tokens per call (longer spans).
- **Outputs**: $\approx$ 150 tokens per call.
- **Total Tokens**: $\approx$ 40,000 input tokens, $\approx$ 15,000 output tokens.

**Total Estimated Cost per run**: **~$0.015**

## Summary
The total cost of running these scaled experiments is very small (~$0.18 total), which falls well within standard API limits and budgets. However, the *latency* of making ~1,700 synchronous network requests is the primary reason the H1 experiment takes around 20-30 minutes to complete.
