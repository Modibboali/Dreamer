import argparse

import numpy as np
import torch

from actor import Actor
from config import Config
from world_model import WorldModel


def load_agent(settings=None, checkpoint_dir="checkpoint"):
    settings = settings or Config()
    wm = WorldModel(
        hidden_dim=settings.hidden_dim,
        a_dim=settings.action_dim,
        groups=settings.groups,
        classes=settings.classes,
        hidden_head=settings.hidden_head,
    ).to(settings.device)
    actor = Actor(
        latent_dim=settings.latent_dim,
        action_dim=settings.action_dim,
        hidden_dim=settings.ac_hidden_dim,
    ).to(settings.device)

    wm.load_state_dict(torch.load(
        f"{checkpoint_dir}/wm.pth", map_location=settings.device
    ))
    actor.load_state_dict(torch.load(
        f"{checkpoint_dir}/actor.pth", map_location=settings.device
    ))
    wm.eval()
    actor.eval()
    return wm, actor


def _reset_env(env, seed=None):
    result = env.reset(seed=seed) if seed is not None else env.reset()
    if isinstance(result, tuple) and len(result) == 2:
        return result
    return result, {}


def _step_env(env, action):
    result = env.step(int(action))
    if len(result) == 5:
        obs, reward, terminated, truncated, info = result
        return obs, float(reward), bool(terminated), bool(truncated), info
    if len(result) == 4:
        obs, reward, done, info = result
        return obs, float(reward), bool(done), False, info
    raise ValueError(f"Unexpected environment step result of length {len(result)}.")


@torch.no_grad()
def collect_gameplay(env, wm, actor, steps, device, seed=None):
    """Run the trained policy in an Atari environment and collect real frames."""
    obs, _ = _reset_env(env, seed=seed)
    action_mask = np.asarray(env.action_mask, dtype=np.bool_)
    if action_mask.shape != (18,) or not action_mask.any():
        raise ValueError("Atari environment has an invalid action mask.")
    mask = torch.as_tensor(action_mask, dtype=torch.bool, device=device)

    h, s = wm.rssm.init_state(1, device)
    previous_action = torch.zeros(1, 18, device=device)
    frames = [np.asarray(obs, dtype=np.uint8)]
    actions = []
    total_reward = 0.0

    for _ in range(steps):
        obs_tensor = torch.as_tensor(obs, device=device).unsqueeze(0)
        embed = wm.encoder(obs_tensor)
        h, s, _, _ = wm.rssm.obs_step(
            h_prev=h,
            s_prev=s,
            a_prev=previous_action,
            obs_embed=embed,
        )

        action_dist = actor(h, s, mask)
        action_onehot = action_dist.sample()
        action = int(action_onehot.argmax(dim=-1).item())
        if not action_mask[action]:
            raise RuntimeError(f"Actor selected masked Atari action {action}.")

        next_obs, reward, terminated, truncated, _ = _step_env(env, action)
        actions.append(action)
        total_reward += reward
        frames.append(np.asarray(next_obs, dtype=np.uint8))
        previous_action = action_onehot
        obs = next_obs
        if terminated or truncated:
            break

    return frames, actions, total_reward


def watch_atari(
    game="breakout",
    steps=500,
    out_path=None,
    fps=30,
    checkpoint_dir="checkpoint",
    seed=0,
):
    """Evaluate one Atari game and write the actual gameplay as a GIF."""
    from envs.atari import GAMES, make_atari

    if game not in GAMES:
        raise ValueError(f"Unknown game '{game}'. Available games: {list(GAMES)}")
    if steps <= 0 or fps <= 0:
        raise ValueError("steps and fps must be positive.")

    settings = Config()
    wm, actor = load_agent(settings, checkpoint_dir=checkpoint_dir)
    env = make_atari(game)
    if out_path is None:
        out_path = f"{game}_gameplay.gif"

    try:
        frames, actions, total_reward = collect_gameplay(
            env, wm, actor, steps, settings.device, seed=seed
        )
        import imageio.v2 as imageio
        imageio.mimsave(out_path, frames, duration=1.0 / fps, loop=0)
    finally:
        env.close()

    print(
        f"saved {out_path}; game={game}; frames={len(frames)}; "
        f"actions={len(actions)}; return={total_reward:.1f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", default="breakout")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--out", default=None)
    parser.add_argument("--checkpoint-dir", default="checkpoint")
    args = parser.parse_args()
    watch_atari(
        game=args.game,
        steps=args.steps,
        fps=args.fps,
        out_path=args.out,
        checkpoint_dir=args.checkpoint_dir,
    )
