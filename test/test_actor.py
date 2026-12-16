import numpy as np
import pytest
import torch

from actor import Actor

try:
    from envs.atari import make_all_atari
except (ImportError, OSError) as exc:
    pytest.skip(f"Atari dependencies unavailable: {exc}", allow_module_level=True)


BATCH_SIZE = 6
HIDDEN_DIM = 600
STOCHASTIC_DIM = 1024
ACTION_DIM = 18


def test_actor_masks_and_gradients():
    envs = make_all_atari()
    try:
        masks = np.stack([env.action_mask for env in envs.values()])
    finally:
        for env in envs.values():
            env.close()

    action_mask = torch.tensor(masks, dtype=torch.bool)
    actor = Actor(
        latent_dim=HIDDEN_DIM + STOCHASTIC_DIM,
        action_dim=ACTION_DIM,
        hidden_dim=400,
    )
    h = torch.randn(BATCH_SIZE, HIDDEN_DIM)
    s = torch.randn(BATCH_SIZE, STOCHASTIC_DIM)

    dist = actor(h, s, action_mask)
    probs = dist.probs
    actions = dist.sample()

    assert probs.shape == (BATCH_SIZE, ACTION_DIM)
    assert actions.shape == (BATCH_SIZE, ACTION_DIM)
    assert torch.allclose(
        probs.sum(dim=-1), torch.ones(BATCH_SIZE), atol=1e-6
    )
    assert torch.all(probs[~action_mask] == 0)

    sampled_indices = actions.argmax(dim=-1)
    assert torch.all(action_mask.gather(1, sampled_indices[:, None]))

    loss = -dist.log_prob(actions).mean()
    loss.backward()
    assert actor.fc3.weight.grad is not None
    assert torch.isfinite(actor.fc3.weight.grad).all()

    h_seq = torch.randn(BATCH_SIZE, 10, HIDDEN_DIM)
    s_seq = torch.randn(BATCH_SIZE, 10, STOCHASTIC_DIM)
    seq_dist = actor(h_seq, s_seq, action_mask)
    assert seq_dist.probs.shape == (BATCH_SIZE, 10, ACTION_DIM)

    expanded_mask = action_mask[:, None, :].expand_as(seq_dist.probs)
    assert torch.all(seq_dist.probs[~expanded_mask] == 0)
