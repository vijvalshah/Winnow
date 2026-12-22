"""M5 gate (DESIGN.md §14, headline): "Swap to acceptance reward. First
novel result. If it doesn't beat M4, Hypothesis 1 is wrong." First real
run of this — trains two fresh routing heads on the same real MeetingBank
triples, one under TACO-RL's fidelity reward (M(y_comp, y_orig)), one under
this project's acceptance reward (M(y_comp, y_acc)), both using REAL
generations from a real LLM for every reward evaluation, then compares
which one actually produces better real answers.

Scope: budget=1.0 (no retention compression) isolates ROUTING behavior
specifically — M3 already showed the retention head isn't trained enough
yet to layer on top without conflating two unresolved variables. Routing
action space is intentionally tiny (skip vs. retrieve-all) so the
comparison is about WHEN to retrieve, matching the mechanism this project
actually validated with GRPO (tests/test_s4_rl_fidelity.py, test_s5_rl_acceptance.py).

Small scale (4 triples, group_size=4, 3 epochs) to keep real API spend low
— this is a real signal check, not a benchmark-grade H1 validation.
"""

from __future__ import annotations

from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

from compiler.codebook.render import FixedFragmentRenderer
from compiler.codebook.store import CodeStore
from compiler.codebook.vq import VectorQuantizer
from compiler.data.adapters import meetingbank
from compiler.encoder.backbone import Backbone
from compiler.encoder.retention import RetentionHead
from compiler.encoder.routing import RoutingHead, build_action_space
from compiler.llm.openai_client import OpenAIGenerator
from compiler.reward.acceptance import AcceptanceReward
from compiler.reward.cost import CostWeights
from compiler.serve.api import Compiler
from compiler.train.s4_rl_fidelity import S4Config, S4Trainer
from compiler.train.s5_rl_acceptance import S5Config, S5Trainer

SMOOTHING = SmoothingFunction().method1
SUMMARIZE_INSTRUCTION = meetingbank.SUMMARIZE_INSTRUCTION


def bleu(candidate: str, reference: str) -> float:
    cand_tokens = candidate.lower().split()
    ref_tokens = reference.lower().split()
    if not cand_tokens or not ref_tokens:
        return 0.0
    return sentence_bleu([ref_tokens], cand_tokens, smoothing_function=SMOOTHING)


class FullTranscriptRetriever:
    def __init__(self, candidates_by_query: dict[str, list[str]]):
        self.candidates_by_query = candidates_by_query

    def retrieve(self, query, corpora, k, tool):
        return self.candidates_by_query.get(query, [])


def build_compiler(backbone, action_space):
    routing = RoutingHead(hidden_size=backbone.hidden_size, action_space=action_space)
    retention = RetentionHead(hidden_size=backbone.hidden_size)  # untrained; budget=1.0 means it's a no-op anyway
    vq = VectorQuantizer(num_codes=4, code_dim=backbone.hidden_size)
    store = CodeStore(vq)
    renderer = FixedFragmentRenderer(num_codes=4)
    return Compiler(backbone, routing, retention, vq, store, renderer)


def main() -> int:
    print("Loading real MeetingBank triples...")
    triples_all = meetingbank.load(split="train", limit=1000)
    triples = [t for t in triples_all if len(" ".join(t.candidates)) <= 1200 and len(t.candidates) > 1][:16]
    print(f"Using {len(triples)} triples.\n")

    backbone = Backbone(device="cpu")
    action_space = build_action_space(corpora_universe=["meetingbank"], k_values=(10,), tools=("vector",))
    print(f"Action space size: {len(action_space)} (skip vs. retrieve-all)\n")

    generator = OpenAIGenerator(max_tokens=150)
    retriever = FullTranscriptRetriever({t.query: t.candidates for t in triples})

    # --- pre-compute y_orig once per triple (uncompressed generation) for the fidelity reward ---
    print("Generating y_orig (uncompressed) once per triple, for the fidelity reward...")
    y_orig = {t.id: generator(SUMMARIZE_INSTRUCTION, [" ".join(t.candidates)]) for t in triples}

    # === M4: fidelity reward ===
    print("\n--- Training routing head under FIDELITY reward (M(y_comp, y_orig)) ---")
    compiler_m4 = build_compiler(backbone, action_space)

    def fidelity_reward(triple, action):
        compiled = compiler_m4.compile_with_action(
            triple.query, action, retriever=retriever, budget=1.0
        )
        summary = generator.generate_from_prompt(f"{SUMMARIZE_INSTRUCTION}\n\n{compiled.prompt}")
        return bleu(summary, y_orig[triple.id])

    s4 = S4Trainer(
        backbone, compiler_m4.routing_head, fidelity_reward,
        S4Config(epochs=6, group_size=8, lr=5e-4, entropy_coef=0.3),
    )
    s4_losses = s4.fit(triples)
    print(f"S4 losses: {[round(l, 3) for l in s4_losses]}")

    # === M5: cost-aware acceptance reward ===
    print("\n--- Training routing head under ACCEPTANCE reward (M(y_comp, y_acc), cost-aware) ---")
    compiler_m5 = build_compiler(backbone, action_space)
    reward = AcceptanceReward(metric_fn=bleu, weights=CostWeights(lambda_tok=1e-5, lambda_ret=1e-4, lambda_lat=0.0))
    s5 = S5Trainer(
        compiler_m5, reward, retriever,
        S5Config(epochs=6, group_size=8, lr=5e-4, entropy_coef=0.3, budget=1.0),
    )
    s5_losses = s5.fit(triples)
    print(f"S5 losses: {[round(l, 3) for l in s5_losses]}")

    # === Evaluate both trained policies on the SAME triples: real generation, real BLEU vs accepted ===
    import torch

    print("\n--- Policy probabilities after training (P(skip)) ---")
    for t in triples:
        pooled = backbone.encode_eval([f"{t.query} [user:anon] [role:default]"]).pooled
        with torch.no_grad():
            p4 = torch.softmax(compiler_m4.routing_head.logits(pooled), dim=-1)[0]
            p5 = torch.softmax(compiler_m5.routing_head.logits(pooled), dim=-1)[0]
        skip_idx = next(i for i, a in enumerate(action_space) if a.skip)
        print(f"  {t.id}: M4 P(skip)={p4[skip_idx].item():.3f}  M5 P(skip)={p5[skip_idx].item():.3f}")

    print("\n--- Evaluating both trained policies (argmax action, real generation) ---\n")
    m4_scores, m5_scores = [], []
    for t in triples:
        m4_action = compiler_m4.routing_head.argmax(
            backbone.encode_eval([f"{t.query} [user:anon] [role:default]"]).pooled
        )[0]
        m5_action = compiler_m5.routing_head.argmax(
            backbone.encode_eval([f"{t.query} [user:anon] [role:default]"]).pooled
        )[0]

        m4_compiled = compiler_m4.compile_with_action(t.query, m4_action, retriever=retriever, budget=1.0)
        m5_compiled = compiler_m5.compile_with_action(t.query, m5_action, retriever=retriever, budget=1.0)

        m4_summary = generator.generate_from_prompt(f"{SUMMARIZE_INSTRUCTION}\n\n{m4_compiled.prompt}")
        m5_summary = generator.generate_from_prompt(f"{SUMMARIZE_INSTRUCTION}\n\n{m5_compiled.prompt}")

        m4_score = bleu(m4_summary, t.accepted)  # scored against the REAL reference, for both
        m5_score = bleu(m5_summary, t.accepted)
        m4_scores.append(m4_score)
        m5_scores.append(m5_score)

        print(f"{t.id}: M4(fidelity)-trained action skip={m4_action.skip}  BLEU-vs-accepted={m4_score:.3f}")
        print(f"           M5(acceptance)-trained action skip={m5_action.skip}  BLEU-vs-accepted={m5_score:.3f}")

    mean_m4 = sum(m4_scores) / len(m4_scores)
    mean_m5 = sum(m5_scores) / len(m5_scores)
    print("\n" + "=" * 60)
    print(f"Mean BLEU-vs-accepted, M4 (fidelity-trained) policy:   {mean_m4:.3f}")
    print(f"Mean BLEU-vs-accepted, M5 (acceptance-trained) policy: {mean_m5:.3f}")
    print(
        f"\nM5 gate (Hypothesis 1): M5 {'BEATS' if mean_m5 > mean_m4 else 'DOES NOT BEAT'} M4 on this run."
    )
    print(
        "n=4 triples, 3 epochs, group_size=4 — this is a real signal from real generations, "
        "not a statistically powered result. Treat as directional."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
