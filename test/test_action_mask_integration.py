import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from types import SimpleNamespace

from actor import Actor
from critic import Critic
from imagine import imagine_rollout
from losses import compute_loss
from replay_buffer import ReplayBuffer
from train import collect_episode, collect_episode_batch, train_actor_critic


ACTION_DIM = 18


class FakeEnv:
    def __init__(self, mask):
        self.action_mask = np.asarray(mask, dtype=np.bool_)
        self.valid_actions = np.flatnonzero(self.action_mask)
        self.actions = []
        self.steps = 0

    def reset(self, seed=None):
        self.steps = 0
        return np.zeros((4, 4, 3), dtype=np.uint8), {}

    def step(self, action):
        assert self.action_mask[action]
        self.actions.append(int(action))
        self.steps += 1
        obs = np.full((4, 4, 3), self.steps, dtype=np.uint8)
        return obs, 1.0, False, self.steps >= 3, {}

    def close(self):
        pass


class FakeRSSM:
    def __init__(self, anchor):
        self.anchor = anchor

    def init_state(self, batch, device):
        return (
            torch.zeros(batch, 2, device=device),
            torch.zeros(batch, 2, device=device),
        )

    def obs_step(self, h_prev, s_prev, a_prev, obs_embed):
        h = h_prev + 1.0
        s = s_prev + 1.0
        return h, s, None, None

    def imagine_step(self, h_prev, s_prev, a_prev):
        return h_prev + 1.0 + self.anchor, s_prev + 1.0, None


class FakeWorldModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))
        self.rssm = FakeRSSM(self.anchor)
        self.encoder = nn.Identity()
        self.reward_head = nn.Linear(4, 255)
        self.continue_head = nn.Linear(4, 1)
        self.twohot = FakeTwoHot()

    def observe(self, obs_seq, action_seq):
        batch, time = action_seq.shape[:2]
        device = action_seq.device
        return {
            "h_seq": torch.zeros(batch, time, 2, device=device),
            "s_seq": torch.zeros(batch, time, 2, device=device),
        }


class FakeTwoHot:
    def decode(self, probs):
        return probs[..., 0]

    def encode(self, values):
        result = torch.zeros(*values.shape, 255, device=values.device)
        result[..., 0] = 1.0
        return result


def make_mask(valid):
    mask = np.zeros(ACTION_DIM, dtype=np.bool_)
    mask[valid] = True
    return mask


def test_collector_and_replay_preserve_mask_and_action():
    mask = make_mask([0, 4, 9])
    env = FakeEnv(mask)
    wm = FakeWorldModel()
    actor = Actor(latent_dim=4, action_dim=ACTION_DIM, hidden_dim=8)
    buffer = ReplayBuffer(obs_shape=(4, 4, 3), max_episodes=4, max_steps=3)

    collect_episode(
        env, wm, actor, buffer, max_steps=3, device=torch.device("cpu")
    )

    assert env.actions
    assert all(mask[action] for action in env.actions)
    assert np.array_equal(buffer.actions[0, :3], env.actions)
    assert np.array_equal(buffer.action_masks[0], mask)


def test_parallel_episode_collection_preserves_each_game_mask():
    from concurrent.futures import ThreadPoolExecutor

    mask_a = make_mask([0, 4])
    mask_b = make_mask([2, 9])
    envs = {"game_a": FakeEnv(mask_a), "game_b": FakeEnv(mask_b)}
    wm = FakeWorldModel()
    actor = Actor(latent_dim=4, action_dim=ACTION_DIM, hidden_dim=8)
    buffer = ReplayBuffer(obs_shape=(4, 4, 3), max_episodes=4, max_steps=3)

    with ThreadPoolExecutor(max_workers=2) as executor:
        stats = collect_episode_batch(
            envs,
            ["game_a", "game_b"],
            wm,
            actor,
            buffer,
            max_steps=3,
            action_dim=ACTION_DIM,
            device=torch.device("cpu"),
            random_actions=True,
            first_episode_index=0,
            executor=executor,
        )

    assert [item["game"] for item in stats] == ["game_a", "game_b"]
    assert buffer.num_episodes == 2
    for index, mask in enumerate((mask_a, mask_b)):
        assert np.array_equal(buffer.action_masks[index], mask)
        assert np.all(mask[buffer.actions[index, :3]])


def test_replay_mixed_masks_are_aligned():
    buffer = ReplayBuffer(obs_shape=(4, 4, 3), max_episodes=4, max_steps=2)
    mask_a = make_mask([0, 1])
    mask_b = make_mask([2, 3])
    obs = [np.zeros((4, 4, 3), dtype=np.uint8)] * 3

    buffer.add_episode(obs, [0, 1], [0.0, 0.0], action_mask=mask_a)
    buffer.add_episode(obs, [2, 3], [0.0, 0.0], action_mask=mask_b)
    np.random.seed(0)
    _, actions, _, _, masks = buffer.sample_sequence(batch_size=20, seq_len=2)

    for row_actions, row_mask in zip(actions, masks):
        assert np.all(row_mask[row_actions])
        assert np.array_equal(row_mask, mask_a) or np.array_equal(row_mask, mask_b)


def test_imagination_and_loss_use_per_start_masks():
    torch.manual_seed(0)
    wm = FakeWorldModel()
    actor = Actor(latent_dim=4, action_dim=ACTION_DIM, hidden_dim=8)
    critic = Critic(latent_dim=4, hidden_dim=8)
    target_critic = Critic(latent_dim=4, hidden_dim=8)
    masks = torch.zeros(3, ACTION_DIM, dtype=torch.bool)
    masks[0, [0, 1]] = True
    masks[1, [2, 3]] = True
    masks[2, [4, 5]] = True

    rollout = imagine_rollout(
        wm,
        actor,
        torch.zeros(3, 2),
        torch.zeros(3, 2),
        action_mask=masks,
        horizon=3,
    )
    sampled = rollout["action_seq"].argmax(dim=-1)
    expanded_masks = masks.unsqueeze(0).expand(3, -1, -1)
    assert torch.all(expanded_masks.gather(-1, sampled.unsqueeze(-1)))
    assert torch.equal(rollout["action_mask"], masks)

    actor_loss, critic_loss = compute_loss(
        wm,
        actor,
        critic,
        target_critic,
        wm.twohot,
        rollout,
    )
    assert torch.isfinite(actor_loss)
    assert torch.isfinite(critic_loss)
    (actor_loss + critic_loss).backward()
    assert actor.fc3.weight.grad is not None
    assert critic.fc3.weight.grad is not None
    assert all(parameter.grad is None for parameter in wm.parameters())


def test_train_actor_critic_does_not_backpropagate_into_world_model():
    wm = FakeWorldModel()
    actor = Actor(latent_dim=4, action_dim=ACTION_DIM, hidden_dim=8)
    critic = Critic(latent_dim=4, hidden_dim=8)
    target_critic = Critic(latent_dim=4, hidden_dim=8)
    mask = make_mask([0, 1])
    buffer = ReplayBuffer(obs_shape=(4, 4, 3), max_episodes=2, max_steps=2)
    observations = [np.zeros((4, 4, 3), dtype=np.uint8)] * 3
    buffer.add_episode(
        observations, [0, 1], [0.0, 0.0], action_mask=mask
    )

    settings = SimpleNamespace(
        batch_size=1,
        seq_len=2,
        device=torch.device("cpu"),
        action_dim=ACTION_DIM,
        hidden_dim=2,
        s_dim=2,
        horizon=2,
        entropy_coef=3e-4,
        lam=0.95,
        grad_clip=100.0,
        tau=0.98,
    )
    actor_opt = torch.optim.Adam(actor.parameters(), lr=1e-3)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=1e-3)

    actor_loss, critic_loss = train_actor_critic(
        buffer,
        wm,
        actor,
        critic,
        target_critic,
        actor_opt,
        critic_opt,
        settings,
    )

    assert torch.isfinite(actor_loss)
    assert torch.isfinite(critic_loss)
    assert any(parameter.grad is not None for parameter in actor.parameters())
    assert any(parameter.grad is not None for parameter in critic.parameters())
    assert all(parameter.grad is None for parameter in wm.parameters())
