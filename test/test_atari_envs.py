
import numpy as np

from envs.atari import GAMES, make_atari


def test_environment(game):
    env = make_atari(game)

    try:
        obs, info = env.reset(seed=42)

        assert obs.shape == (64, 64, 3)
        assert obs.dtype == np.uint8
        assert env.action_mask.shape == (18,)
        assert env.action_mask.dtype == np.bool_
        assert env.action_mask.any()

        print(f"\nGame: {game}")
        print("Observation:", obs.shape, obs.dtype)
        print("Valid actions:", env.valid_actions.tolist())
        print(
            "Valid action meanings:",
            [
                env.unwrapped.get_action_meanings()[i]
                for i in env.valid_actions
            ],
        )

        total_reward = 0.0

        for step in range(100):
            action = int(np.random.choice(env.valid_actions))

            obs, reward, terminated, truncated, info = env.step(
                action
            )

            total_reward += reward

            assert obs.shape == (64, 64, 3)
            assert obs.dtype == np.uint8

            if terminated or truncated:
                break

        print("Steps:", step + 1)
        print("Reward:", total_reward)
        print("Environment test passed.")

    finally:
        env.close()


if __name__ == "__main__":
    for game in GAMES:
        test_environment(game)
