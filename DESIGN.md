# Personalization Compiler — End-to-End Build & Research Doc
### v2 — routing promoted to first-class; continual learning, integration surface, cost model, and multi-agent handoff added

**Status:** Design complete, implementation not started
**Phase 1:** Black-box (text backend) — primary scope
**Phase 1.5:** Multi-agent handoff — §15
**Phase 2:** White-box (KV backend) — §16, previewed only
**Readers:** Claude Code (implementation), project researcher (experiments, math)

> **What changed from v1.** v1 described a *compaction* system: it selected spans from candidates that some other retriever had already fetched, and injected preference codes. That is a compression paper. This version makes **routing** — deciding what to retrieve, from which corpus, or whether to retrieve at all — a first-class trained head alongside retention and codebook.
>
> The reason v1 got this wrong is worth recording, because it is a trap the implementation can fall into again: the capacity ceiling (§2.3) was used to justify narrowing scope, but that ceiling constrains **how much knowledge** a compact representation can carry. A routing decision is a handful of bits. Knowledge capacity and decision capacity are different quantities and the limit on one does not transfer to the other.
>
> Consequence: "replaces RAG" now has a precise, measurable meaning (§2.2) instead of being a slogan with a caveat attached.

---

## 1. How to use this document

§2–§4 are context; read once. §5–§13 are the working spec — implement in order. §14 is the milestone ladder with kill criteria; check against it before advancing.

Research items appear inline as **[R-n]** and are consolidated in §17. An **[R-n]** flag means *this is not settled; do not let an implementation assume it away.* Some are literature searches, some derivations, some experiments that must run before the next stage is meaningful. They are the research content of the project; the code around them is scaffolding.

Conventions:
- **FROZEN** — never trained. If a training loop touches it, that is a bug.
- **HYPOTHESIS** — a claim the project exists to test, not a premise to build on. Measure it; do not tune it away.

---

## 2. Thesis and scope

### 2.1 What we are building

A small trained **policy layer** that sits between a user (or a corpus) and a frozen LLM. It has three learned heads over one shared encoder trunk:

| Head | Decides | When it runs |
|---|---|---|
| **Routing** | what to retrieve, from where, how much, or whether to retrieve at all | before retrieval |
| **Retention** | which returned spans survive | after retrieval |
| **Codebook** | which learned preference/role codes apply | after retrieval |

None of the three generates language. Their operations are **decide**, **select**, and **look up**. This is what keeps the artifact small, deterministic, auditable, and incapable of fabricating content absent from both its input and its codebook.

Phase 1 emits **text**, so it works against any API. Phase 2 emits **KV tensors**, requiring open weights but reaching far higher knowledge capacity.

### 2.2 What it replaces, precisely

| Currently done by | Replaced? | Mechanism |
|---|---|---|
| Fine-tuning for persona, tone, format, role | **Yes, fully** | codebook + retention; per-role heads replace per-role fine-tunes |
| Fine-tuning for bounded, stable knowledge | **Yes** | codebook internalizes policies, conventions, rule semantics |
| RAG's prompt-construction / serialization | **Yes** | retention head replaces "concatenate top-k into prompt" |
| **RAG as an architecture** | **Yes, and this is now measurable** | routing head learns *when retrieval is unnecessary* — see below |
| Retrieval as an available operation | **No** | retrieval stays, demoted to a dumb tool the policy calls |
| Fine-tuning for cost/latency (distillation) | **No** | different problem; composes rather than competes |

**The precise form of the "replaces RAG" claim.** The routing head can learn to emit `skip_retrieval` when the codebook already carries what the query needs. Every skipped retrieval is one vector-DB round trip, one reranker pass, and one block of retrieved tokens eliminated. That converts a slogan into a metric: **retrieval-call reduction rate at matched output quality** (§13.4). We are not deleting retrieval; we are learning not to need it, and reporting how often.

This also aligns us with a real independent trend — practitioners moving from frozen-embedding retrieval to retrieval as a learnable policy (§4.4), for the additional reason that a persistent vector index of proprietary data is itself an enterprise liability.

### 2.3 The honest ceiling — scoped correctly this time

**Limit 1 — knowledge capacity.** The text backend emits a subsequence of its input plus `M` codes from a codebook of size `K`. Information is bounded by the retained-span budget plus `M·log₂(K)` bits. You cannot address arbitrary facts from a large corpus through a small fixed dictionary. Counting argument; not an engineering gap.

**Limit 2 — measured degradation.** The Cartridges authors report prompt-compression methods degrade rapidly above roughly 2× compression (arXiv:2506.06266, Fig. 4). TACO-RL's near-parity-with-uncompressed result sits at 2× for this reason.

**What these limits do NOT constrain:**
- **Routing decisions.** A corpus choice, a `k` value, a skip flag — tens of bits. Unaffected.
- **Persona, format, role behavior.** Low-entropy, highly compressible, exactly what a codebook is good at.
- **Inter-agent state handoff** (§15), where the payload is a decision trace rather than a knowledge dump.

**Defensible Phase 1 claim:**

> Replaces fine-tuning for behavior; replaces RAG's injection layer at ~2–3× compression; and learns to skip retrieval entirely on the subset of queries where learned codes suffice — on any API, with the target model frozen.

Anything stronger will not survive a technical reviewer or an enterprise buyer asking where the document text comes from.

**[R-1]** The 2× figure is reported for *pruning-based* compression. Our codebook injects information not present in the input. Whether that shifts the degradation curve, and by how much, is unmeasured and is a central empirical question. §13.3 must produce this curve explicitly, with and without codebook.

---

## 3. The gap we are filling

Three contributions survived the literature review. All three are **mechanism-portable** — they apply identically to the text backend and the KV backend, which decouples the research contribution from the black-box/white-box engineering choice.

### 3.1 Objective: fidelity → acceptance

Both leading systems cap themselves at reproducing what the full context would have done:

- TACO-RL's reward is `M(y_comp, y_orig)` — divergence between output-from-compressed and output-from-original prompt.
- Cartridges' objective is context distillation — reproduce in-context-learning behavior.

Neither optimizes for **what the user actually accepted**. This matters because the full prompt was never optimal for that user: it holds retrieved context, not the user's preferences about how to use it. An acceptance objective has a ceiling *above* the uncompressed prompt; a fidelity objective is bounded below it by construction.

**HYPOTHESIS 1** — replacing `M(y_comp, y_orig)` with `M(y_comp, y_acc)` measurably improves task and preference outcomes at matched compression.

### 3.2 Injection, not only pruning

Token pruning emits a subsequence of its input and structurally cannot add signal absent from the text. A codebook can.

**HYPOTHESIS 2** — a VQ codebook injecting learned preference codes beats pruning-only compression at equal token budget, and shifts the degradation curve (**[R-1]**).

### 3.3 Routing as a learned policy in a non-generative model

Agentic-retrieval work (§4.4) has established that retrieval becomes a learnable policy once it is a tool call — but it learns that policy by **RL-fine-tuning the generative agent model itself**. We learn it in a ~150M non-generative encoder head, leaving the large model entirely frozen.

**HYPOTHESIS 3** — a small non-generative routing head, trained on acceptance signal, achieves a meaningful retrieval-call reduction at matched output quality, without touching the target model's weights.

This is the contribution that makes the system an agent brain rather than a preprocessor, and it is the one v1 omitted.

### 3.4 Domain

Nobody has evaluated compression on agent-memory benchmarks (LoCoMo, LongMemEval, BEAM), where both the commercial pain and the published competitor numbers live. TACO-RL used summarization, QA, and code summarization.

### 3.5 The claim, as it would appear in an abstract

> Existing prompt-compression methods optimize fidelity to the original prompt and can only delete tokens; existing agentic-retrieval methods learn retrieval policies by fine-tuning the generative model. We train a small non-generative policy layer that jointly decides what to retrieve, what to retain, and which learned preference codes to inject, optimized against user-accepted outputs, with the target model frozen and reachable only through a text API. Evaluated on agent-memory benchmarks against compression baselines, production memory systems, and per-user adapters.

Every clause is defensible. Do not inflate it.

---

## 4. Prior art

Read this before writing code. Three of these are close enough that accidental reimplementation is a live risk.

### 4.1 Black-box compression (our lane)

**LLMLingua** (arXiv:2310.05736, EMNLP 2023) — small LM computes token perplexity, drops low-perplexity tokens. Budget controller allocates compression across instruction/demonstration/question; iterative token-level compression; distribution alignment between small and target model. Up to 20×. Black-box compatible including Claude.

**LongLLMLingua** (arXiv:2310.06839) — question-aware via contrastive perplexity; addresses position bias.

**LLMLingua-2** (ACL 2024) — reframes compression as **token classification** on a bidirectional encoder (XLM-RoBERTa-large), trained by data distillation from GPT-4. Our retention head inherits this architecture.

**TACO-RL** (arXiv:2409.13035, ACL 2025 Findings) — **closest prior art; read first.** LLMLingua-2's encoder classifier trained with REINFORCE against a task-specific reward, computed by generating from both original and compressed prompts with a cheaper LLM (GPT-3.5-Turbo) and scoring divergence, plus a compression-budget penalty. Reports 8–189% improvement over prior compression at matched rate and latency; >14% BLEU at 2× on MeetingBank rising to 45% at 6×.

> Our training loop for the *retention* head is largely this. The novelty is the objective (§3.1), the codebook (§3.2), and the routing head (§3.3).

**Also survey for baselines and metric ideas:** RECOMP, Selective Context, DAC (arXiv:2507.11942), Style-Compress, ICPC, K-token merging (arXiv:2604.15153), Prompt Compression survey (arXiv:2410.12388 / ACL 2025.naacl-long.368).

**Theory:** "The Fundamental Limits of Prompt Compression" formalizes prompt compression as **rate-distortion** for hard prompts, and explicitly notes soft-prompt methods are black-box-incompatible. Correct formalism to sit inside; see **[R-8]**.

### 4.2 White-box (Phase 2 lane)

**Cartridges** (arXiv:2506.06266) — trains a small KV cache per corpus offline via **self-study**: synthetic conversations about the corpus + context-distillation objective. Naive next-token prediction on the corpus does *not* work. Matches ICL at **38.6× less memory, 26.4× higher throughput**; extends effective context 128k → 484k on MTOB; +11.0 chrF over ICL on a textbook's first 130k tokens; **cartridges compose at inference without retraining.** Training cost amortizes over all queries against that corpus.

> Composability is our "curated agent per department, loaded together" requirement, already demonstrated. Phase 2 = Cartridges with our objective, not a new architecture.

**xRAG** (arXiv:2405.13792, NeurIPS 2024) — two-layer MLP modality bridge projects a frozen retriever's embedding into the LLM's space as one token. Both retriever and LLM frozen; bridge <0.1% of LLM params. >10% average gain on six knowledge-intensive tasks, 3.53× FLOPs reduction. **Weak on multi-hop** (HotpotQA, FactKG). Reported single-token information preservation is poor: ~0.45× downstream performance, 0.50 grounding, 0.28× entity preservation.

**E2P** (arXiv:2505.17051) — user embeddings → soft-token prefix, frozen backbone, validated in production for music/podcast personalization.

**USER-LLM** (Google, WWW'25 Companion, DOI 10.1145/3701716.3715463) — user encoder + cross-attention with Perceiver compression; up to 78.1× computation reduction vs text-prompt personalization.

**Gist tokens, AutoCompressors, ICAE, 500xCompressor, UltraGist, LLoCO** — soft-prompt family; all require model modification; all black-box-incompatible.

**Activation steering** — CAA, RepE, BiPO, ITI. `vgel/repeng` trains a control vector in under a minute; `llama.cpp` supports control vectors as a first-class flag; pretrained vectors on HuggingFace Hub. Coarse but nearly free — **one-day baseline before Phase 2** (**[R-13]**).

**OPPU** — one PEFT adapter per user. The expensive baseline we claim to replace; implement as comparison, not component.

### 4.3 Shipped products (commercial baseline)

**Mem0, Zep/Graphiti, Letta (MemGPT), Cognee** — all four are orchestration-plus-database. An LLM call extracts/consolidates facts at write time; embeddings or graph traversal retrieve at read time. **None trains a model on user data.** Mem0's per-write LLM call is flagged by practitioners as a real cost line needing async batching. Mem0's 2026 algorithm reports ~6,956 tokens per retrieval call vs ~26,000 for full context.

> The positioning lane is crowded and funded; the mechanism lane is open. Every shipped competitor still serializes text into a prompt.

### 4.4 Agentic retrieval — prior art for the routing head

A parallel line replaces frozen-embedding retrieval with **retrieval as a learnable policy**: once retrieval is a tool call, RL can optimize it, which is impossible for a frozen embedding model. Representative systems: **Search-R1**, **CoSearch**, **Agentic-RAG-R1**; production patterns include grep-based code search in coding agents with no persistent index. Reported gains over conventional RAG are substantial, and an additional stated motivation is that a persistent embedded index of proprietary data is an enterprise liability.

**Crucial distinction for our positioning:** these methods learn the policy by **RL-fine-tuning the generative agent model**. We learn it in a small non-generative head with the large model frozen. That is Hypothesis 3, and this literature is the correct baseline family for it.

**[R-14]** — survey this line properly before implementing the routing head. Sources so far are partly secondary; get the primary papers, their action spaces, their reward shaping, and their reported retrieval-call statistics. Two specific questions: (a) has anyone learned a retrieval policy in a *non-generative* model? (b) what action-space factorizations have been tried, and which were unstable? This is the least-surveyed area of the design and the most likely place to find that part of Hypothesis 3 is already taken.

### 4.5 Architecture template worth stealing

**Neural audio codecs** — SoundStream, EnCodec, DAC. Continuous signal → discrete codes via **residual VQ** → high-fidelity reconstruction, trained with straight-through estimation and reconstruction losses, no RL. The most battle-tested recipes for stable VQ training (initialization, dead-code restarts, EMA updates, RVQ depth) live here. Steal training tricks from this literature, not the LLM one.

---

## 5. Architecture — Phase 1

### 5.1 Framing: compiler with swappable backends

The LLVM analogy is load-bearing:

```
   frontend                       IR                          backend
┌──────────────┐   ┌───────────────────────────────┐   ┌──────────────────┐
│ query        │──▶│ shared encoder trunk          │──▶│ text emitter     │ Ph.1
│ user / role  │   │  ├── routing logits           │   │ codes + spans    │
│ history      │   │  ├── retention logits         │   ├──────────────────┤
│ corpus spans │   │  └── quantized code stack     │──▶│ KV emitter       │ Ph.2
└──────────────┘   └───────────────────────────────┘   └──────────────────┘
```

Build **one** backend. Keep the trunk/backend boundary clean so the second is a head swap. Building both at once is how this becomes an 18-month project with no numbers.

### 5.2 Components

**Backbone** — bidirectional encoder, `ModernBERT-base` or `DeBERTa-v3-base` (~150M). TACO-RL and LLMLingua-2 both validate encoder-classifier compression at this scale; latency is acceptable on an inference path; runs on modest hardware.

**Routing head (TRAINED)** — pooled query+user representation → factored discrete action (§6.2).

**Retention head (TRAINED)** — linear layer over per-token hidden states → keep/drop logit.

**Codebook (TRAINED)** — VQ dictionary. Per-user/role state is `M` integers, not an adapter.

**Renderer (DETERMINISTIC)** — code indices → short text fragments, concatenated with retained spans.

**[R-3]** The code-index → text-fragment mapping has no published precedent and is the highest-variance design decision in Phase 1. Candidates: (a) fixed hand-authored fragment per code with learned assignment; (b) fragments mined from a phrase inventory; (c) opaque tokens, letting the target model infer meaning from context. Option (c) extends LLMLingua's finding that compressed prompts are human-unreadable yet model-interpretable, but that finding concerns *input-derived* tokens; injected tokens are unproven. Test all three.

**Retriever (EXTERNAL, FROZEN, dumb)** — whatever exists. The routing head calls it; we do not improve it.

**Target LLM (FROZEN)** — Claude via API in deployment; local open-weight 7B as training surrogate.

### 5.3 Inference path — now two-pass

```
PASS 1 — decide
 1. Encode (query ⊕ user/role descriptor) with trunk
 2. Routing head → a_route = (skip?, corpus subset, k, tool)
 3. If skip: go to step 6 with empty candidate set

PASS 2 — compact
 4. Execute retrieval per a_route (external tool)
 5. Re-encode (query ⊕ candidates) with the same trunk
 6. Retention head → keep probabilities; select top-⌈ρN⌉, PRESERVE ORIGINAL ORDER
 7. Codebook lookup for (user, role) → code stack
 8. Render codes → fragments
 9. Emit: fragments ⊕ retained subsequence
10. Single API call to frozen LLM
```

Two trunk passes per query. At 150M params this is acceptable, but it is a real design choice.

**[R-15]** Trunk sharing across passes is untested. Options: (a) same trunk twice — cheapest, preserves the shared-IR story; (b) a separate tiny routing model — decoupled, no interference, more parameters to ship; (c) single pass with routing conditioned on a pooled query-only representation. Measure whether joint training across the two passes helps (shared representation) or hurts (task interference). If (a) shows negative transfer, (b) is the fallback and costs little.

Step 6's order preservation matters and is easy to get wrong: LLMLingua-2 retains original token order rather than reordering by score.

---

## 6. The math

Notation: query `q`, user/role id `u`, candidate token sequence `x = (x_1 … x_N)`, target retention rate `ρ ∈ (0,1]`.

### 6.1 The decision process

With routing added, this is no longer a bandit. It is a **finite-horizon MDP with H = 2**:

```
s_0 = (q, u)                          ← before retrieval
a_0 = a_route                         ← routing action
s_1 = (q, u, x)                       ← after retrieval; x depends on a_0
a_1 = (a_ret, a_code)                 ← retention mask + code indices
r   = terminal reward (§6.5)          ← observed only after the LLM responds
```

One terminal reward, two decision points. Credit assignment across them is the central new difficulty relative to v1. With `H = 2` this is tractable — see §6.6.

### 6.2 Routing head

Factored policy over a structured discrete action, keeping each factor small enough to learn from sparse reward:

```
a_route = (σ, c, k, τ)
  σ ∈ {0,1}            skip retrieval entirely
  c ⊆ C                corpus subset (|C| small, e.g. ≤ 8)
  k ∈ {0,2,4,8,16}      candidates to request
  τ ∈ T                tool choice (vector search, lexical, graph, none)

π_route(a|q,u) = π_σ(σ|q,u) · π_c(c|q,u) · π_k(k|q,u) · π_τ(τ|q,u)
```

Each factor is a softmax head over the pooled trunk representation. Independence across factors is an approximation.

**[R-16]** Factored independence will be wrong in obvious ways — `k` should depend on `c`, and `σ=1` makes the others moot. Options: autoregressive factorization over the action components; masking invalid combinations; a single flat softmax over the (small) joint space. Start flat if `|joint| ≤ ~200`; that sidesteps the issue entirely and is likely fine for realistic `|C|`.

### 6.3 Retention head

```
p_i = σ(wᵀh_i + b)
```

Stage-1 supervised loss against teacher labels (§7.2):

```
L_ret = −(1/N) Σ_i [ y_i log p_i + (1 − y_i) log(1 − p_i) ]
```

Inference: keep the `⌈ρN⌉` highest-`p_i` tokens, emit in original order.

### 6.4 Vector quantization

Continuous user/role latent `z_e ∈ ℝ^d`; codebook `E = {e_1 … e_K}`.

```
k* = argmin_k ‖z_e − e_k‖₂        z_q = e_{k*}
```

VQ-VAE loss (`sg[·]` = stop-gradient, `β ≈ 0.25`):

```
L_vq = ‖sg[z_e] − e_{k*}‖²₂  +  β‖z_e − sg[e_{k*}]‖²₂
        └── codebook loss ──┘     └── commitment loss ──┘
```

Gradient reaches the encoder by **straight-through estimation**: `∂L/∂z_e ← ∂L/∂z_q`.

**Residual VQ** — coarse-to-fine personalization, effective vocabulary `K^M` from `M·K` parameters:

```
r_0 = z_e
for m = 1 … M:
    k_m = argmin_k ‖r_{m−1} − e^{(m)}_k‖₂
    r_m = r_{m−1} − e^{(m)}_{k_m}
z_q = Σ_m e^{(m)}_{k_m}
```

Start flat (`M = 1`) for the first working result; upgrade to RVQ after.

**[R-4]** Choose `K` and `M` from measured capacity, not intuition. Tension: too small and distinct users collapse to one code; too large and codes are undertrained while the per-user-storage claim weakens. Estimate the number of distinguishable user/role behaviors in the data before picking values.

**Codebook collapse is the main failure mode.** Mitigations, all from the codec literature:
- k-means init from encoder outputs on a warmup batch
- EMA codebook updates rather than gradient (`γ ≈ 0.99`):
  ```
  N_k ← γN_k + (1−γ)n_k
  m_k ← γm_k + (1−γ) Σ_i z_{e,i}·1[k_i = k]
  e_k ← m_k / N_k
  ```
- dead-code restart: reinit codes with usage below threshold to random encoder outputs
- low-dim codebook with projections in/out (DAC-style); L2-normalized codes

Log codebook usage histogram and perplexity every epoch. Concentration on a few codes means the run is dead regardless of the loss curve.

### 6.5 Cost-aware acceptance reward

This is where routing changes the objective qualitatively. v1's reward priced tokens only. With a routing head, the policy controls **retrieval calls and latency too**, so those must be priced or the head has no reason to ever skip.

```
r = M(y_comp, y_acc)
      − λ_tok · (tokens_in + tokens_out)
      − λ_ret · (retrieval calls issued)
      − λ_lat · (measured latency)
```

Compared with prior work:

```
TACO-RL:  r = M(y_comp, y_orig)   − budget penalty     ← fidelity ceiling, tokens only
v1:       r = M(y_comp, y_acc)    − budget penalty     ← acceptance, tokens only
v2:       r = M(y_comp, y_acc)    − token/retrieval/latency costs
```

The `λ_ret` term is what makes "learns not to retrieve" a trained behavior rather than a hoped-for emergent one. Setting it *is* the cost-model question (§11) — it should be derived from real prices, not hand-tuned.

Budget constraint on compression, TACO-RL's form with `δ = |x_c| − ρ|x|` and tolerance `L`:

```
r ← r  if −L ≤ δ < L,  else r_0 (negative constant)
```

A Lagrangian variant gives smoother gradients and deserves an ablation:

```
r = M(y_comp, y_acc) − λ · max(0, |x_c|/|x| − ρ) − (cost terms)
```

**[R-5]** Choice of `M` is a research problem, not a detail. Candidates: embedding cosine similarity; task metric (F1/EM/BLEU/ROUGE); a small learned reward model on accept/edit/reject signal; LLM-as-judge. Each has a distinct reward-hacking surface (§18). Ablate explicitly; a wrong `M` silently yields a metric-gaming compiler.

**[R-17]** The `λ` coefficients define a quality-versus-cost Pareto frontier, not a single operating point. Report the frontier by sweeping `λ_ret`, rather than reporting one tuned setting — that is both more honest and more useful, since different deployments sit at different points. Derive initial values from §11.

### 6.6 Gradient estimation and credit assignment

Discrete actions, non-differentiable target model. Per-head treatment:

**Routing head (H=2 credit assignment).** With one terminal reward and two decision points, REINFORCE with per-step baselines:

```
∇_θ J = 𝔼 [ (r − b_0) ∇_θ log π_route(a_0|s_0) + (r − b_1) ∇_θ log π_1(a_1|s_1) ]
```

Because `H = 2`, exact per-step baselines are cheap; a learned value head is optional. **GRPO-style group-relative advantage avoids a value network entirely** — sample `G` full trajectories per input:

```
A_i = (r_i − mean(r_{1..G})) / std(r_{1..G})
```

This is attractive here: it handles both decision points uniformly and needs no critic.

**Retention head.** REINFORCE/GRPO as in TACO-RL. Reward is sequence-level while actions are per-token, so **variance is the central practical difficulty. The baseline is not optional.**

**Codebook head.** Straight-through or Gumbel-softmax — biased but pathwise-differentiable and much lower variance, which matches codec practice:

```
ŷ_k = exp((log π_k + g_k)/τ) / Σ_j exp((log π_j + g_j)/τ),   g ∼ Gumbel(0,1),  τ: 1.0 → 0.1
```

**[R-6]** Recommended split, to be validated: straight-through/Gumbel for the codebook; GRPO for routing and retention. Whether one unified estimator does better is unmeasured. Do not assume the split is optimal.

**[R-18]** Joint training of three heads against one sparse terminal reward is the largest optimization risk in the project — larger than any single head. Plan for staged unfreezing (§8) rather than training all three from scratch simultaneously, and log per-head gradient norms to detect one head's signal drowning another.

### 6.7 Theoretical framing

Rate-distortion formalism for prompt compression minimizes expected distortion subject to a rate constraint, where the compressed prompt is a **subsequence of the input**.

Our setting breaks that in two ways:
1. The codebook contributes `M·log₂(K)` bits that are *not* a subsequence — information from the training distribution rather than the current prompt.
2. The routing head makes the input itself a **decision variable**: `x` depends on `a_0`, so the rate is chosen, not given.

**[R-7]** Extend the characterization to this setting: total rate `R = R_subsequence + R_codebook`, with the subsequence source *selected by policy*. Concretely — under what conditions on the user-behavior distribution are codebook bits worth more than subsequence bits at fixed total rate? That is the formal statement of Hypothesis 2. The routing extension (rate as a control variable) is a further and, as far as I know, untouched generalization. Tractable and would materially strengthen a paper.

**[R-8]** Read "The Fundamental Limits of Prompt Compression" in full before attempting **[R-7]**; the blog summary is insufficient. Check its distortion-measure assumptions and whether the query-aware case is handled.

---

## 7. Data pipeline

### 7.1 The training triple

```json
{
  "id":         "str",
  "user_id":    "str | null",
  "role_id":    "str | null",
  "query":      "str",
  "candidates": "list[str]",
  "accepted":   "str",
  "routing_observed": {
      "corpora_hit": ["str"],
      "k_used": "int",
      "tool": "str",
      "retrieval_was_necessary": "bool | null"
  },
  "source":     "benchmark_name | production",
  "meta":       {"timestamp": "...", "edit_distance_from_model_output": "int | null"}
}
```

`accepted` is the naturally-occurring gold label — the response the user accepted, edited into, or that a human agent wrote. **No manual annotation anywhere in this project.** That is the pipeline's main design virtue; preserve it.

`routing_observed` is new in v2 and is what makes routing trainable at all.

### 7.2 Teacher labels

**Retention labels (S1).** Use a strong model offline (Claude) to mark which candidate spans were load-bearing for producing `accepted`. Mirrors LLMLingua-2's GPT-4 data distillation. Yields span-level `y_i` for free.

**Routing labels (S2').** Derive `retrieval_was_necessary` by counterfactual: generate an answer with candidates and without, score both against `accepted`. If the no-retrieval answer scores within tolerance, retrieval was unnecessary — a positive `skip` label. This gives supervised warm-start labels for the routing head without annotation, and is a cheap batch job.

**[R-19]** Counterfactual routing labels are a new construction here with no precedent I know of. Two risks: (a) the surrogate's no-retrieval ability differs from Claude's, so necessity labels may not transfer (couples to **[R-11]**); (b) label imbalance — if retrieval is almost always necessary in benchmark data, the `skip` class starves and the head learns to never skip. Measure the base rate *first*; if skip-positives are under ~5%, the routing head cannot be trained on that dataset and you need data where the codebook plausibly suffices.

**[R-9]** Teacher retention-label quality is an unmeasured dependency. Validate on 100–200 hand-checked examples by ablating marked vs. unmarked spans and measuring answer degradation. A biased teacher silently caps everything downstream.

### 7.3 Data sources, in order

1. **Public agent-memory benchmarks** — LoCoMo, LongMemEval (arXiv:2410.10813), BEAM (arXiv:2510.27246). Immediate triples, no waiting, and direct comparison against Mem0's and Zep's published numbers.
2. **MeetingBank** — needed to reproduce TACO-RL and confirm the loop is correct (§14 M3).
3. **A multi-corpus setting** — required for routing. Benchmarks with a single corpus cannot exercise the `c` factor. May need construction by merging benchmarks and treating each as a corpus.
4. **Own interaction data** — later, once the loop is proven; where genuine per-user personalization becomes testable.

**[R-10]** Public benchmarks may lack the per-user behavioral variance needed to test Hypothesis 1 and the multi-corpus structure needed for Hypothesis 3. Assess early. If true, a small purpose-built collection (even 20 users × 100 interactions, over 3–4 distinct corpora) may be a prerequisite for M4/M5 — and that has lead time worth starting in parallel with M0.

---

## 8. Training stages

Staged unfreezing, not simultaneous training (**[R-18]**).

| Stage | Trains | Objective | Gate |
|---|---|---|---|
| S0 | nothing | reproduce published baselines | LLMLingua-2 numbers reproduce on MeetingBank |
| S1 | retention | supervised BCE (§6.3) | match LLMLingua-2 at 2× |
| S2 | routing | supervised on counterfactual labels (§7.2) | beats always-retrieve on cost at matched quality |
| S3 | + codebook | VQ + straight-through (§6.4) | healthy codebook usage, no collapse |
| S4 | retention + codebook | preference RL, fidelity reward | reproduces TACO-RL-style gains |
| S5 | **all three, cost-aware** | acceptance reward (§6.5) | beats S4 |
| S6 | nothing | transfer validation | surrogate reward correlates with Claude |

### 8.1 The surrogate, and its risk

The deployment target is behind an API: no gradients, and thousands of reward evaluations per run would be prohibitive. Reward is therefore computed against a **self-hosted open-weight 7B**. TACO-RL does the analogous thing with GPT-3.5-Turbo — a cheaper model than the eventual target — so this is precedented.

**This is the project's largest single technical risk.** The design assumes representations that help the surrogate help Claude. Indirect support exists (LLMLingua reports strong models recover key information from compressed prompts, suggesting convergent economical encodings across scales) but our codes are *injected* rather than input-derived, which weakens the analogy, and routing necessity labels depend on surrogate ability in a second way (**[R-19]**).

**[R-11]** S6 is a gate, not a formality. Hold out a slice; compute reward under surrogate and under Claude for identical compiled inputs; report rank correlation. **Pre-register a threshold before looking (suggest Spearman ρ ≥ 0.5).** On failure, the fallback is gradient-free optimization directly against Claude (OPRO / DSPy-optimizer / TextGrad style). Budget for that branch now rather than discovering it at M7.

---

## 9. Continual and online updating

v1 had no answer for the thousandth accepted output arriving after training. For a personalization product that is the operating model, not a detail.

### 9.1 What must update, and how often

| Component | Cadence | Mechanism |
|---|---|---|
| Per-user code assignment | per interaction | re-quantize `z_e` from updated history; no training |
| Codebook entries | periodic (daily/weekly) | EMA update on new data; dead-code restart |
| Retention head | periodic (weekly/monthly) | replay-buffered fine-tune |
| Routing head | periodic | same, with fresh counterfactual labels |
| Trunk | rarely | full retrain |

The cheap and frequent path is code *assignment*, which is a forward pass and an argmin. That is the design paying off: adopting a new preference does not require retraining anything.

### 9.2 Cold start

A new user has no code stack. Options, in order of preference: (a) role-level default codes; (b) nearest-neighbour code stack from a similar user's latent; (c) zero codes, retention-only, until enough history accumulates. Option (c) is the safe default and degrades to a pure compression system — which is a graceful floor rather than a failure.

### 9.3 Drift and forgetting

Preference drift means a user's correct code stack changes over time. Re-quantization handles this automatically if `z_e` is computed from a recency-weighted history window. The harder problem is **catastrophic forgetting in the heads** when fine-tuning on recent data only; standard mitigation is a reservoir replay buffer sampling across the full history.

**[R-20]** Online codebook updates interacting with a frozen-ish retention head is untested and structurally worrying: shifting code semantics under a head trained against the old semantics could silently degrade quality with no error signal. Test explicitly — measure quality on a fixed held-out set after each codebook update, and consider whether codebook updates must trigger head refresh. This is the most likely source of slow production degradation.

**[R-21]** Define the recency-weighting window for `z_e` empirically. Too short and the system is unstable; too long and it fails to adapt. This is measurable on temporally-ordered data (LongMemEval has temporal structure).

---

## 10. Integration surface — the plug-anywhere deliverable

"Works on Claude, WhatsApp, or your own agent" was asserted in v1 with no artifact behind it. Making it real is a milestone (§14 M8), and it is what turns research into something usable.

### 10.1 Core API

One function, everything else is adapters:

```python
def compile(
    query: str,
    user_id: str | None = None,
    role_id: str | None = None,
    retriever: Retriever | None = None,   # if None and routing says retrieve, raises
    budget: float = 0.5,                   # target retention rate ρ
) -> Compiled:
    ...

@dataclass
class Compiled:
    prompt: str                # drop-in replacement for your context block
    codes: list[int]           # for logging / audit
    routing: RoutingDecision   # what it decided and why
    stats: CompileStats        # tokens saved, retrieval calls avoided, latency
```

`routing` and `codes` being first-class in the return type is deliberate: **auditability is a feature**, especially for regulated buyers. You can log exactly which codes fired and which corpora were consulted for any request.

### 10.2 Adapters to ship

| Surface | Form |
|---|---|
| Anthropic / OpenAI SDK | thin wrapper that compiles the context block before the call |
| OpenAI-compatible proxy | drop-in base-URL swap; compiles server-side; zero client code change |
| MCP server | exposes `compile` as a tool for agent frameworks |
| Webhook handler | for WhatsApp / Slack / arbitrary bots |
| LangChain / LlamaIndex | retriever-wrapper implementing their interfaces |

The OpenAI-compatible proxy is the highest-leverage one: it makes adoption a one-line change and requires no framework buy-in.

**[R-22]** The proxy pattern needs a decision on where user identity comes from — header, API key mapping, or request body. This has security implications (a compromised header lets one user request another's codes) and should be designed before implementation, not after.

---

## 11. Cost model — compute this before writing code

v1 logged cost per query but never stated the economic thesis. The break-even number is computable now and determines whether the project is worth doing at all.

### 11.1 Baseline (Mem0-style memory layer)

```
C_base = p_in·T_full + p_out·T_out + (W/Q)·C_extract + C_vecdb
```
where `p_in`, `p_out` are token prices, `T_full` prompt tokens, `W/Q` writes per query, `C_extract` the per-write LLM extraction call, `C_vecdb` amortized vector-DB cost.

### 11.2 Ours

```
C_ours = p_in·T_comp + p_out·T_out + C_enc + C_train/Q_total + (1−s)·C_retrieval
```
where `T_comp` is compressed prompt tokens, `C_enc` two forward passes of a 150M encoder, `C_train` one-time training amortized over lifetime queries `Q_total`, and `s` the **retrieval-skip rate** from the routing head.

### 11.3 Break-even

```
p_in·(T_full − T_comp)  +  (W/Q)·C_extract  +  s·C_retrieval
        >  C_enc  +  C_train/Q_total
```

Three savings terms against two costs. Note the asymmetry that makes this favorable: `C_enc` is small and fixed (a 150M encoder forward pass, milliseconds, CPU-viable), `C_train` amortizes toward zero with volume, while the savings scale *linearly with query volume*. The eliminated per-write extraction call is likely the largest single term against a Mem0-style baseline, and it is eliminated entirely rather than reduced — we train once instead of calling an LLM per write.

**[R-23]** Populate this with real numbers **before M0**. Inputs needed: current token prices; realistic `T_full` from the target benchmark; measured `C_enc` (benchmark the encoder on target hardware, CPU and GPU); estimated `C_train` (GPU-hours × rate); plausible `W/Q` and `Q_total` for a mid-size enterprise deployment. Output: break-even query volume, and the sensitivity of that number to `s`. If break-even lands above realistic enterprise volume, the economic thesis fails and the project should be repositioned as a quality play rather than a cost play — which is a legitimate outcome but changes every external claim. **This is a day of spreadsheet work that could redirect months of engineering. Do it first.**

**[R-24]** `λ_ret` in §6.5 should be derived from `C_retrieval` in this model, not tuned. Write down the derivation so the reward function is economically grounded rather than arbitrary.

---

## 12. Repo structure and interfaces

```
compiler/
├── data/
│   ├── triples.py            # schema, validation, serialization
│   ├── adapters/             # locomo.py, longmemeval.py, beam.py, meetingbank.py
│   ├── teacher_retention.py  # Claude-based span labeling (S1)
│   └── teacher_routing.py    # counterfactual necessity labels (S2)
├── encoder/
│   ├── backbone.py           # ModernBERT/DeBERTa wrapper → per-token hidden states
│   ├── routing.py            # factored/flat action head, sampling, masking
│   └── retention.py          # keep/drop head, top-ρ selection, order preservation
├── codebook/
│   ├── vq.py                 # flat VQ: quantize, losses, EMA, dead-code restart
│   ├── rvq.py                # residual VQ (M stages)
│   ├── render.py             # code indices → text fragments ([R-3])
│   └── store.py              # per-user code stacks, cold start, re-quantization
├── reward/
│   ├── metrics.py            # candidate M(·,·) implementations
│   ├── cost.py               # token/retrieval/latency pricing (from §11)
│   ├── budget.py             # hard-tolerance and Lagrangian variants
│   └── surrogate.py          # local 7B generation for reward
├── train/
│   ├── s1_retention.py
│   ├── s2_routing.py
│   ├── s3_codebook.py
│   ├── s4_rl_fidelity.py     # TACO-RL reproduction arm
│   └── s5_rl_acceptance.py   # joint, cost-aware — the headline
├── online/
│   ├── requantize.py         # per-interaction code reassignment
│   ├── codebook_update.py    # EMA + restarts on new data
│   └── replay.py             # reservoir buffer for head refresh
├── eval/
│   ├── harness.py            # task metric, tokens, retrieval calls, latency, cost
│   ├── baselines/            # llmlingua2, taco_rl, mem0, zep, full_context,
│   │                         #   always_retrieve, oppu, search_r1_style
│   └── ablations.py          # §13.5
├── serve/
│   ├── api.py                # compile() core
│   ├── proxy.py              # OpenAI-compatible proxy
│   ├── mcp_server.py
│   └── adapters/             # sdk wrappers, webhook, langchain, llamaindex
├── backends/
│   ├── text.py               # Phase 1 emitter
│   └── kv.py                 # Phase 2 stub — do not implement yet
└── configs/
```

### 12.1 Interfaces to fix early

Stability here is what makes the Phase 2 backend a head swap rather than a rewrite:

```python
@dataclass
class CompiledIR:
    latent: Tensor                 # [d] shared trunk output
    routing_action: RoutingAction
    retention_logits: Tensor       # [N]
    code_indices: list[int]        # length M
    kept_span_ids: list[int]

class Backend(Protocol):
    def emit(self, ir: CompiledIR, x: list[str]) -> BackendOutput: ...
    # text backend -> str
    # kv backend   -> dict[int, tuple[Tensor, Tensor]]   # per-layer K, V

class Reward(Protocol):
    def __call__(self, compiled: str, accepted: str,
                 stats: CompileStats) -> float: ...       # stats carries cost terms
```

`CompiledIR` is the contract. Do not let backend-specific fields leak in.

---

## 13. Evaluation

### 13.1 Benchmarks

LoCoMo, LongMemEval, BEAM (agent memory, competitor numbers exist); MeetingBank (TACO-RL reproduction); a constructed multi-corpus setting (routing); own held-out production data once available.

### 13.2 Baselines — all run, none merely cited

| Baseline | Tests |
|---|---|
| Full uncompressed context | the fidelity ceiling we aim to exceed |
| LLMLingua-2 | standard compression |
| TACO-RL (reproduced) | closest prior art; the fidelity arm of Hypothesis 1 |
| **Always-retrieve (routing ablated)** | the routing arm of Hypothesis 3 |
| **Search-R1-style RL retrieval** | agentic-retrieval comparison for Hypothesis 3 (**[R-14]**) |
| Mem0, Zep | commercial baseline |
| Naive top-k RAG | what most teams run |
| OPPU-style per-user adapter | the expensive alternative we replace |

### 13.3 The curve that must be produced

Task metric vs. compression ratio, with and without codebook, spanning 1×–8×. This produces **[R-1]** and is the single most informative plot in the project.

### 13.4 Routing metrics (new in v2)

- **Retrieval-skip rate `s`** at matched output quality — the quantitative form of "replaces RAG"
- Corpus-selection accuracy against observed/counterfactual labels
- Cost-quality Pareto frontier across `λ_ret` (**[R-17]**)
- Regret vs. an oracle router with hindsight knowledge of necessity

### 13.5 Ablations — these are the results, not extras

1. **Acceptance vs. fidelity reward** at matched compression → Hypothesis 1. *Headline.*
2. **Codebook on/off** at matched token budget → Hypothesis 2.
3. **Routing on/off** → Hypothesis 3.
4. Compression-degradation curve ± codebook → **[R-1]**.
5. Surrogate → Claude transfer correlation → **[R-11]** gate.
6. `K`, `M`, RVQ depth sweep → **[R-4]**.
7. Renderer variants (a/b/c) → **[R-3]**.
8. Reward metric `M` variants → **[R-5]**.
9. Estimator per head → **[R-6]**.
10. Trunk sharing across passes → **[R-15]**.
11. Action-space factorization → **[R-16]**.
12. Per-user vs. per-role code granularity.
13. Cold-start strategies → §9.2.
14. Online-update stability → **[R-20]**.

### 13.6 Log on every run

Task metric; prompt and completion tokens separately; retrieval calls issued; compiler latency; end-to-end cost per query; codebook usage histogram and perplexity; achieved vs. requested compression; per-head gradient norms.

---

## 14. Milestones and kill criteria

| # | Milestone | Kill / branch criterion |
|---|---|---|
| **M-1** | **Cost model populated (§11)** | **[R-23]**. If break-even exceeds realistic volume, reposition as a quality play before building. One day; can redirect months. |
| M0 | Env, data adapters, baseline reproduction | LLMLingua-2 must reproduce, else the harness is wrong. Fix before proceeding. |
| M1 | Triple pipeline + retention teacher labels | **[R-9]** must pass. |
| M2 | Routing labels + skip base-rate measured | **[R-19]**. If skip-positives <~5%, this dataset cannot train routing. Get different data before M5. |
| M3 | S1 retention head supervised | If it can't match LLMLingua-2 at 2×, it's a data or backbone problem. **Do not proceed to RL — RL will not rescue a broken encoder.** |
| M4 | Reproduce TACO-RL (fidelity reward) | Confirms the RL loop works *before* the objective changes. Skipping makes later failure unattributable. |
| M5 | **Swap to acceptance reward** | **First novel result.** If it doesn't beat M4, Hypothesis 1 is wrong → §14.1. |
| M6 | **Add codebook** | **Second novel result.** No gain → drop it; you have a TACO-RL variant with a better objective. Smaller, still publishable. |
| M7 | **Add routing, cost-aware joint training** | **Third novel result, and the agent-brain claim.** No cost reduction at matched quality → routing head fails; **[R-18]** or **[R-19]** is the likely cause. |
| M8 | Claude transfer validation | **[R-11]** gate. Failure → gradient-free branch, re-plan. |
| M9 | Integration surface (§10), proxy first | The usable-artifact milestone. |
| M10 | Full agent-memory comparison vs Mem0/Zep | The commercial claim. |
| M11 | Writeup + open-source release | — |
| M12 | Phase 1.5: multi-agent handoff (§15) | Only after M10. |
| M13+ | Phase 2: KV backend (§16) | Only after M10. |

### 14.1 If Hypothesis 1 fails at M5

Not project death; the causes are diagnosable. Likely: insufficient per-user variance (**[R-10]** → collect purpose-built data); a reward metric blind to preference (**[R-5]** → learned reward model); acceptance signal too noisy (→ weight by edit distance, filter low-confidence accepts). Exhaust these before abandoning the objective claim.

### 14.2 If Hypothesis 3 fails at M7

Routing is the newest and least de-risked head. Check in order: skip base rate (**[R-19]**); whether `λ_ret` is large enough to make skipping profitable (**[R-24]**); whether joint training drowned the routing signal (**[R-18]** — try freezing retention/codebook and training routing alone); whether the benchmark has real corpus ambiguity to route over. Falling back to a **routing-only, retention-only system with no codebook** is still a legitimate contribution — a small non-generative learned retrieval policy against a frozen model — and is the natural salvage.

---

## 15. Phase 1.5 — multi-agent handoff

Flagged as fully open earlier and then dropped from v1 because no benchmark exists. Absence of a benchmark is a reason to sequence it late, not to omit it from the design.

**The idea.** In orchestrator-worker or agent-handoff architectures, agents pass state to each other as full text — transcripts, summaries, retrieved context re-serialized at every hop. The compiler's codes are already a compact state representation. Agent A hands agent B a code stack plus retained spans instead of a paragraph, cutting cost and latency at every hop. Logging which codes crossed which boundary yields an audit trail of what one agent told another, which regulated buyers value.

**Why it is nearly free once Phase 1 works.** No new mechanism — same trunk, same codebook, same renderer. Only the call site changes: the consumer is another agent rather than a terminal LLM call.

**[R-25]** No benchmark exists for compressed inter-agent messaging. Two options: (a) instrument an existing multi-agent benchmark and measure tokens-per-hop reduction at matched end-to-end task success; (b) construct a benchmark, which is itself a contribution but a large one. Prefer (a). **Check the literature first** — multi-agent benchmarks are proliferating and something suitable may exist; I have not verified this.

**[R-26]** Codes trained for a human user's preferences may not be the right representation for an agent-to-agent channel, where the payload is task state rather than style preference. This may need a second codebook trained on handoff data, which makes Phase 1.5 larger than it appears. Scope it properly before committing.

---

## 16. Phase 2 preview — white-box KV backend

Not specified here; do not implement before M10. What matters now is what carries over.

**Carries over unchanged:** the data pipeline (§7), the acceptance objective (§6.5), the routing head (routing is backend-agnostic — it decides what to fetch regardless of how the result is injected), the evaluation harness (§13), the shared trunk. This is the point of the LLVM framing: the contributions live in the IR and the objective, both backend-agnostic.

**Changes:** the emitter produces per-laye

---

> **[TRUNCATED IN SOURCE]** — the message pasted into this conversation was cut off mid-sentence here (mid-§16, "per-laye..."), reportedly due to a 50,000-character input limit. §16 (remainder), §17 (research-item index, referenced throughout as [R-1]..[R-26]), and §18 (reward hacking, referenced in §6.5/§13.5) were never received. Re-paste those sections if/when needed.
