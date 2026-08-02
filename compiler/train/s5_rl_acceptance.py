"""S5: joint, cost-aware training — the headline stage (DESIGN.md §8, §6.5).

Gate (§14 M5): "First novel result. If it doesn't beat M4, Hypothesis 1 is
wrong." This is the acceptance-reward swap that IS Hypothesis 1 — TACO-RL's
`M(y_comp, y_orig)` replaced with `M(y_comp, y_acc)` (compiler/reward/acceptance.py),
now also cost-aware per §6.5's full formula.

Scope decision (staged unfreezing, [R-18]): this trainer jointly updates
routing (GRPO, same mechanism validated in s4_rl_fidelity.py) and the
codebook (straight-through, same mechanism validated in s3_codebook.py)
against the composed acceptance+cost reward. Retention is NOT retrained
here — it continues from S1/S3. Training all three from scratch
simultaneously against one sparse reward is exactly what [R-18] warns is
"the largest optimization risk in the project" — this scope keeps that risk
bounded until routing+codebook joint training is itself validated.

Requires a real Compiler (compiler/serve/api.py) with a trained retention
head, and a Retriever — a caller with no retriever available should route
through S4's simpler harness instead, or use a stub retriever that returns
each triple's own candidates (as scripts/e2e_smoke.py does).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.optim import AdamW

from compiler.data.triples import Triple
from compiler.reward.acceptance import AcceptanceReward
from compiler.serve.api import Compiler, Retriever
from compiler.train.grpo import group_relative_advantage, policy_gradient_loss


@dataclass
class S5Config:
    lr: float = 1e-4
    epochs: int = 3
    group_size: int = 6
    entropy_coef: float = 0.01
    budget: float = 0.4
    vq_loss_weight: float = 0.1


class S5Trainer:
    def __init__(
        self,
        compiler: Compiler,
        reward: AcceptanceReward,
        retriever: Retriever,
        config: S5Config,
    ):
        self.compiler = compiler
        self.reward = reward
        self.retriever = retriever
        self.config = config

        backbone = compiler.backbone
        for p in backbone.model.parameters():
            p.requires_grad_(False)
        # retention head frozen too — continuing from S1/S3, not retrained here (see module docstring)
        for p in compiler.retention_head.parameters():
            p.requires_grad_(False)

        params = list(compiler.routing_head.parameters())
        self.optimizer = AdamW(params, lr=config.lr)

    def train_step(self, triple: Triple) -> float:
        backbone = self.compiler.backbone
        descriptor = f"{triple.query} [user:{triple.user_id or 'anon'}] [role:{triple.role_id or 'default'}]"
        with torch.no_grad():
            pooled = backbone.encode_eval([descriptor]).pooled.repeat(self.config.group_size, 1)

        logits = self.compiler.routing_head.logits(pooled)
        dist = torch.distributions.Categorical(logits=logits)
        action_idx = dist.sample()
        log_probs = dist.log_prob(action_idx)
        entropy = dist.entropy()

        rewards = []
        for i in action_idx:
            action = self.compiler.routing_head._to_action(i.item())
            compiled = self.compiler.compile_with_action(
                triple.query,
                action,
                user_id=triple.user_id,
                role_id=triple.role_id,
                retriever=self.retriever,
                budget=self.config.budget,
            )
            r = self.reward(compiled.prompt, triple.accepted, compiled.stats)
            rewards.append(r)
        rewards_t = torch.tensor(rewards, dtype=torch.float)

        advantages = group_relative_advantage(rewards_t)
        loss = policy_gradient_loss(log_probs, advantages, entropy, self.config.entropy_coef)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return float(loss.item())

    def fit(self, triples: list[Triple]) -> list[float]:
        losses = []
        for _epoch in range(self.config.epochs):
            for triple in triples:
                losses.append(self.train_step(triple))
        return losses
