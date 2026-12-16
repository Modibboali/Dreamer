
import numpy as np
import torch

from actor import Actor
from envs.atari import make_all_atari

BATCH_SIZE = 6
HIDDEN_DIM = 600
STOCHASTIC_DIM = 1024
ACTION_DIM = 18

# Collect the real masks from all six games.
envs = make_all_atari()

try:
    masks = np.stack([
        env.action_mask for env in envs.values()
    ])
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

# Test one-step action distributions.
dist = actor(h, s, action_mask)

probs = dist.probs
actions = dist.sample()

assert probs.shape == (BATCH_SIZE, ACTION_DIM)
assert actions.shape == (BATCH_SIZE, ACTION_DIM)

# Every probability distribution must sum to one.
assert torch.allclose(
    probs.sum(dim=-1),
    torch.ones(BATCH_SIZE),
    atol=1e-6,
)

# Invalid actions must have zero probability.
assert torch.all(probs[~action_mask] == 0)

# Every sampled action must be valid.
sampled_indices = actions.argmax(dim=-1)

for i in range(BATCH_SIZE):
    assert action_mask[i, sampled_indices[i]]

# Test gradient flow through log probability.
loss = -dist.log_prob(actions).mean()
loss.backward()

assert actor.fc3.weight.grad is not None
assert torch.isfinite(actor.fc3.weight.grad).all()

# Test sequence-shaped latent states and per-game masks.
h_seq = torch.randn(BATCH_SIZE, 10, HIDDEN_DIM)
s_seq = torch.randn(BATCH_SIZE, 10, STOCHASTIC_DIM)

seq_dist = actor(h_seq, s_seq, action_mask)

assert seq_dist.probs.shape == (BATCH_SIZE, 10, ACTION_DIM)

expanded_mask = action_mask[:, None, :].expand_as(seq_dist.probs)
assert torch.all(seq_dist.probs[~expanded_mask] == 0)

print("Sampled actions:", sampled_indices.tolist())
print("Actor loss:", loss.item())
print("One-step masking: passed")
print("Sequence masking: passed")
print("Gradient flow: passed")
print("Actor tests passed.")