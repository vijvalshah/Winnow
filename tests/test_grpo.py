import pytest

torch = pytest.importorskip("torch")

from compiler.train.grpo import group_relative_advantage, policy_gradient_loss


def test_group_relative_advantage_zero_mean_unit_scale():
    rewards = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    adv = group_relative_advantage(rewards)
    assert adv.mean().item() == pytest.approx(0.0, abs=1e-5)
    assert adv.std().item() == pytest.approx(1.0, abs=1e-2)


def test_group_relative_advantage_zero_variance_group_no_blowup():
    rewards = torch.tensor([1.0, 1.0, 1.0, 1.0])
    adv = group_relative_advantage(rewards)
    assert torch.isfinite(adv).all()
    assert torch.allclose(adv, torch.zeros_like(adv), atol=1e-3)


def test_group_relative_advantage_highest_reward_gets_highest_advantage():
    rewards = torch.tensor([0.1, 0.9, 0.5])
    adv = group_relative_advantage(rewards)
    assert adv[1] > adv[2] > adv[0]


def test_policy_gradient_loss_pushes_toward_positive_advantage_actions():
    # a log_prob paired with positive advantage should pull loss down
    # (lower loss = more probability mass on that action) more than a
    # log_prob paired with negative advantage, for the same magnitude.
    log_probs_good = torch.tensor([-0.1], requires_grad=True)
    log_probs_bad = torch.tensor([-0.1], requires_grad=True)
    positive_adv = torch.tensor([1.0])
    negative_adv = torch.tensor([-1.0])

    loss_good = policy_gradient_loss(log_probs_good, positive_adv, entropy=None)
    loss_bad = policy_gradient_loss(log_probs_bad, negative_adv, entropy=None)
    # positive advantage -> loss = -(1 * -0.1) = 0.1
    # negative advantage -> loss = -(-1 * -0.1) = -0.1
    assert loss_good.item() > loss_bad.item()


def test_policy_gradient_loss_entropy_bonus_reduces_loss():
    log_probs = torch.tensor([-0.1])
    advantages = torch.tensor([1.0])
    entropy = torch.tensor([2.0])
    loss_no_entropy = policy_gradient_loss(log_probs, advantages, entropy=None)
    loss_with_entropy = policy_gradient_loss(log_probs, advantages, entropy=entropy, entropy_coef=0.5)
    assert loss_with_entropy < loss_no_entropy
