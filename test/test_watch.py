import numpy as np
import torch

from test.test_action_mask_integration import FakeWorldModel
from actor import Actor
from watch import collect_gameplay


class FakeAtariEnv:
    def __init__(self):
        self.action_mask = np.zeros(18, dtype=np.bool_)
        self.action_mask[[0, 5, 9]] = True
        self.actions = []
        self.steps = 0

    def reset(self, seed=None):
        self.steps = 0
        return np.zeros((4, 4, 3), dtype=np.uint8), {}

    def step(self, action):
        assert self.action_mask[action]
        self.actions.append(action)
        self.steps += 1
        return (
            np.full((4, 4, 3), self.steps, dtype=np.uint8),
            1.0,
            False,
            self.steps >= 4,
            {},
        )


def test_visualization_collector_only_executes_valid_actions():
    env = FakeAtariEnv()
    wm = FakeWorldModel()
    actor = Actor(latent_dim=4, action_dim=18, hidden_dim=8)
    frames, actions, total_reward = collect_gameplay(
        env, wm, actor, steps=4, device=torch.device("cpu")
    )

    assert actions
    assert all(env.action_mask[action] for action in actions)
    assert len(frames) == len(actions) + 1
    assert total_reward == float(len(actions))
