
from typing import Optional

import ale_py
import gymnasium as gym
import numpy as np

# Register ALE environments with Gymnasium.
gym.register_envs(ale_py)

GAMES = {
    "breakout": "ALE/Breakout-v5",
    "pong": "ALE/Pong-v5",
    "space_invaders": "ALE/SpaceInvaders-v5",
    "qbert": "ALE/Qbert-v5",
    "seaquest": "ALE/Seaquest-v5",
    "ms_pacman": "ALE/MsPacman-v5",
}

ACTION_DIM = 18
OBS_SHAPE = (64, 64, 3)

# Canonical ALE full-action ordering.
ACTION_MEANINGS = (
    "NOOP",
    "FIRE",
    "UP",
    "RIGHT",
    "LEFT",
    "DOWN",
    "UPRIGHT",
    "UPLEFT",
    "DOWNRIGHT",
    "DOWNLEFT",
    "UPFIRE",
    "RIGHTFIRE",
    "LEFTFIRE",
    "DOWNFIRE",
    "UPRIGHTFIRE",
    "UPLEFTFIRE",
    "DOWNRIGHTFIRE",
    "DOWNLEFTFIRE",
)

def build_action_mask(env):
    """
    Construct an 18-dimensional mask.

    The environment uses the full ALE action space, but the mask
    enables only actions in that game's minimal action set.
    """
    ale = env.unwrapped.ale

    legal_actions = [
        action.value for action in ale.getLegalActionSet()
    ]

    minimal_actions = {
        action.value for action in ale.getMinimalActionSet()
    }

    if len(legal_actions) != ACTION_DIM:
        raise RuntimeError(
            f"Expected {ACTION_DIM} ALE actions, "
            f"received {len(legal_actions)}."
        )

    mask = np.asarray(
        [action in minimal_actions for action in legal_actions],
        dtype=np.bool_,
    )

    if not mask.any():
        raise RuntimeError("Action mask contains no valid actions.")

    # The first ALE action must be NOOP because AtariPreprocessing
    # uses it during no-op reset.
    if not mask[0]:
        raise RuntimeError("NOOP must be available.")

    return mask

class AtariEnv(gym.Wrapper):
    """
    Normalized Atari environment.

    Observations: uint8, shape (64, 64, 3)
    Actions:      integer indices in [0, 17]
    Step API:     obs, reward, terminated, truncated, info
    """

    def __init__(self, env, game_name, action_mask):
        super().__init__(env)

        self.game_name = game_name
        self.action_mask = action_mask.astype(np.bool_)

        if self.action_mask.shape != (ACTION_DIM,):
            raise ValueError(
                f"Expected mask shape ({ACTION_DIM},), "
                f"got {self.action_mask.shape}."
            )

        self.valid_actions = np.flatnonzero(self.action_mask)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ):
        obs, info = self.env.reset(
            seed=seed,
            options=options,
        )

        self._validate_observation(obs)

        return obs, info

    def step(self, action):
        action = int(action)

        if not 0 <= action < ACTION_DIM:
            raise ValueError(f"Invalid action index: {action}")

        if not self.action_mask[action]:
            raise ValueError(
                f"Action {action} is masked for {self.game_name}."
            )

        obs, reward, terminated, truncated, info = self.env.step(
            action
        )

        self._validate_observation(obs)

        return (
            obs,
            float(reward),
            bool(terminated),
            bool(truncated),
            info,
        )

    def _validate_observation(self, obs):
        if obs.shape != OBS_SHAPE:
            raise RuntimeError(
                f"Expected observation shape {OBS_SHAPE}, "
                f"got {obs.shape}."
            )

        if obs.dtype != np.uint8:
            raise RuntimeError(
                f"Expected uint8 observations, got {obs.dtype}."
            )

def make_atari(
    game: str,
    render_mode: Optional[str] = None,
):
    """
    Create one preprocessed Atari environment.

    The full 18-action space is retained, while the action mask
    identifies the game's minimal action set.
    """

    if game not in GAMES:
        raise ValueError(
            f"Unknown game '{game}'. "
            f"Available games: {list(GAMES.keys())}"
        )

    env_id = GAMES[game]

    base_env = gym.make(
        env_id,
        obs_type="rgb",
        frameskip=1,
        repeat_action_probability=0.25,
        full_action_space=True,
        render_mode=render_mode,
    )

    try:
        action_mask = build_action_mask(base_env)

        env = gym.wrappers.AtariPreprocessing(
            base_env,
            noop_max=30,
            frame_skip=4,
            screen_size=64,
            terminal_on_life_loss=False,
            grayscale_obs=False,
            grayscale_newaxis=False,
            scale_obs=False,
        )

        return AtariEnv(
            env=env,
            game_name=game,
            action_mask=action_mask,
        )

    except Exception:
        base_env.close()
        raise

def make_all_atari(render_mode=None):
    """Create all six initial Atari environments."""
    return {
        game: make_atari(game, render_mode=render_mode)
        for game in GAMES
    }

