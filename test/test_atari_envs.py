import numpy as np
import pytest

try:
    from envs.atari import GAMES, make_atari
except (ImportError, OSError) as exc:
    pytest.skip(f"Atari dependencies unavailable: {exc}", allow_module_level=True)


@pytest.mark.parametrize("game", list(GAMES))
def test_environment(game):
    env = make_atari(game)
    try:
        obs, info = env.reset(seed=42)

        assert obs.shape == (64, 64, 3)
        assert obs.dtype == np.uint8
        assert env.action_mask.shape == (18,)
        assert env.action_mask.dtype == np.bool_
        assert env.action_mask.any()

        total_reward = 0.0
        for step in range(100):
            action = int(np.random.choice(env.valid_actions))
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward

            assert obs.shape == (64, 64, 3)
            assert obs.dtype == np.uint8
            if terminated or truncated:
                break

        assert step >= 0
        assert np.isfinite(total_reward)
    finally:
        env.close()
