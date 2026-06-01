import torch

from verl.trainer.ppo.core_algos import (
    BVBlendEMAState,
    compute_bv_blend_outcome_advantage,
    compute_grpo_outcome_advantage,
)


def test_grpo_uniform_prompt_group_has_zero_advantage():
    rewards = torch.tensor([[0.0], [0.0], [1.0], [1.0]])
    mask = torch.ones_like(rewards)
    prompt_uid = ["p0", "p0", "p1", "p1"]

    advantages, _ = compute_grpo_outcome_advantage(rewards, mask, prompt_uid)

    assert torch.allclose(advantages, torch.zeros_like(advantages))


def test_bv_blend_uses_prompt_local_on_unseen_cluster_then_history_afterward():
    state = BVBlendEMAState(num_clusters=4, gamma=0.9, temperature=0.1, n0=8.0, v_prior=0.25)
    mask = torch.ones(2, 1)
    prompt_uid = ["p0", "p0"]
    cluster_ids = torch.tensor([1, 1])

    first_rewards = torch.tensor([[0.0], [1.0]])
    first_advantages, _ = compute_bv_blend_outcome_advantage(
        first_rewards,
        mask,
        prompt_uid,
        cluster_ids=cluster_ids,
        ema_state=state,
    )

    assert bool(state.seen[1])
    assert torch.allclose(first_advantages.squeeze(), torch.tensor([-1.0, 1.0]), atol=1e-5)

    second_rewards = torch.tensor([[0.0], [0.0]])
    second_advantages, _ = compute_bv_blend_outcome_advantage(
        second_rewards,
        mask,
        prompt_uid,
        cluster_ids=cluster_ids,
        ema_state=state,
        update_state=False,
    )

    assert torch.all(second_advantages < 0.0)
    assert not torch.allclose(second_advantages, torch.zeros_like(second_advantages))


def test_bv_blend_cold_start_uniform_group_matches_paper():
    state = BVBlendEMAState(num_clusters=4)
    rewards = torch.zeros(2, 1)
    mask = torch.ones_like(rewards)
    prompt_uid = ["p0", "p0"]
    cluster_ids = torch.tensor([2, 2])

    advantages, _ = compute_bv_blend_outcome_advantage(
        rewards,
        mask,
        prompt_uid,
        cluster_ids=cluster_ids,
        ema_state=state,
    )

    assert torch.allclose(advantages, torch.zeros_like(advantages))
    assert bool(state.seen[2])
