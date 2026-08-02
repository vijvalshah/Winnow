"""S4: RL fine-tuning of the routing head (DESIGN.md §8, stage S4; §6.6).

Gate (§14): "reproduces TACO-RL-style gains." The doc's S4 stage is
"retention + codebook, preference RL, fidelity reward" — this module
implements the RL machinery (GRPO, §6.6) against the ROUTING head first,
since routing's action is a single categorical choice per example (clean
enough to validate GRPO actually works, see tests/test_s4_rl_fidelity.py's
correctness check) before extending the same estimator to retention's
per-token action space, which the doc flags as the harder case ("reward is
sequence-level while actions are per-token... variance is the central
practical difficulty").

reward_fn is pluggable and takes (Triple, RoutingAction) -> float, matching
this project's Reward protocol in spirit (compiler/interfaces.py) but scoped
to a routing decision rather than a full compiled string, since no
generation model is wired in yet (see STATUS.md's known-gaps section — that
decision is out of scope for this module).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
from torch.optim import AdamW

from compiler.data.triples import Triple
from compiler.encoder.backbone import Backbone
from compiler.encoder.routing import RoutingAction, RoutingHead
from compiler.train.grpo import group_relative_advantage, policy_gradient_loss

RewardFn = Callable[[Triple, RoutingAction], float]


@dataclass
class S4Config:
    lr: float = 1e-4
    epochs: int = 5
    group_size: int = 8
    entropy_coef: float = 0.01


class S4Trainer:
    def __init__(self, backbone: Backbone, routing: RoutingHead, reward_fn: RewardFn, config: S4Config):
        self.backbone = backbone
        self.routing = routing
        self.reward_fn = reward_fn
        self.config = config
        for p in self.backbone.model.parameters():
            p.requires_grad_(False)
        self.optimizer = AdamW(self.routing.parameters(), lr=config.lr)

    def train_step(self, triple: Triple) -> float:
        descriptor = f"{triple.query} [user:{triple.user_id or 'anon'}] [role:{triple.role_id or 'default'}]"
        with torch.no_grad():
            encoded = self.backbone.encode_eval([descriptor])
        pooled = encoded.pooled.detach().repeat(self.config.group_size, 1)  # [G, H]
        pooled.requires_grad_(False)

        # re-run through routing head WITH grad (pooled itself is frozen-backbone
        # output, but routing_head's own params need gradients)
        logits = self.routing.logits(pooled)
        dist = torch.distributions.Categorical(logits=logits)
        action_idx = dist.sample()
        log_probs = dist.log_prob(action_idx)
        entropy = dist.entropy()

        rewards = torch.tensor(
            [self.reward_fn(triple, self.routing._to_action(i.item())) for i in action_idx],
            dtype=torch.float,
        )
        advantages = group_relative_advantage(rewards)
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
