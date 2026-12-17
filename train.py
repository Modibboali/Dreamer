import argparse
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable):
        return iterable

from actor import Actor
from critic import Critic, update_target
from imagine import imagine_rollout
from losses import compute_loss
from replay_buffer import ReplayBuffer
from utils.action_selection import select_env_action, select_random_action
from world_model import WorldModel
from config import Config

ACTION_DIM = 18
OBS_SHAPE = (64, 64, 3)
DEFAULT_ATARI_GAMES = (
    "breakout",
    "pong",
    "space_invaders",
    "qbert",
    "seaquest",
    "ms_pacman",
)


def default_checkpoint_dir():
    """Return a writable checkpoint directory for local and Kaggle runs."""
    kaggle = bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")) or Path(
        "/kaggle/working"
    ).exists()
    return Path("/kaggle/working/checkpoint" if kaggle else "checkpoint")


def configure_cpu_threads(cpu_threads=None):
    """Configure PyTorch CPU parallelism before model execution begins.

    Environment stepping is still sequential, but this lets CPU tensor
    operations use an explicitly selected number of threads when no GPU is
    available. ``None`` leaves PyTorch's default thread policy unchanged.
    """
    if cpu_threads is None:
        return
    cpu_threads = int(cpu_threads)
    if cpu_threads <= 0:
        raise ValueError("cpu_threads must be positive when provided.")
    torch.set_num_threads(cpu_threads)
    try:
        # Inter-op threads can only be changed before parallel work starts.
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # This is harmless when train() is called more than once in a process.
        pass


def save_checkpoints(checkpoint_dir, wm, actor, critic):
    """Save the trained components to a Kaggle-persisted or local directory."""
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save(wm.state_dict(), checkpoint_dir / "wm.pth")
    torch.save(actor.state_dict(), checkpoint_dir / "actor.pth")
    torch.save(critic.state_dict(), checkpoint_dir / "critic.pth")
    print(f"Saved checkpoints to {checkpoint_dir.resolve()}")


def build_agent(settings):
    """Build the one shared world model, actor, and critic."""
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

    critic = Critic(
        latent_dim=settings.latent_dim,
        hidden_dim=settings.ac_hidden_dim,
    ).to(settings.device)
    target_critic = Critic(
        latent_dim=settings.latent_dim,
        hidden_dim=settings.ac_hidden_dim,
    ).to(settings.device)
    target_critic.load_state_dict(critic.state_dict())
    for parameter in target_critic.parameters():
        parameter.requires_grad_(False)

    return wm, actor, critic, target_critic


def _reset_env(env, seed=None):
    """Normalize Gymnasium and legacy Gym reset results."""
    try:
        result = env.reset(seed=seed) if seed is not None else env.reset()
    except TypeError:
        result = env.reset()

    if isinstance(result, tuple) and len(result) == 2:
        return result
    return result, {}


def _step_env(env, action):
    """Normalize Gymnasium's five-tuple and legacy Gym's four-tuple."""
    result = env.step(int(action))
    if len(result) == 5:
        obs, reward, terminated, truncated, info = result
        return obs, float(reward), bool(terminated), bool(truncated), info
    if len(result) == 4:
        obs, reward, done, info = result
        return obs, float(reward), bool(done), False, info
    raise ValueError(f"Unexpected environment step result of length {len(result)}.")


def _get_action_mask(env, action_dim):
    """Read and validate the mask attached to the current environment."""
    mask = getattr(env, "action_mask", None)
    if mask is None:
        # Legacy Crafter compatibility: its action space is smaller than the
        # shared Atari vocabulary, so the unused tail remains masked out.
        action_count = getattr(getattr(env, "action_space", None), "n", None)
        if action_count is None or action_count > action_dim:
            raise ValueError(
                "Environment must expose action_mask or a discrete action "
                "space no larger than the configured action dimension."
            )
        mask = np.zeros(action_dim, dtype=np.bool_)
        mask[:action_count] = True

    mask = np.asarray(mask, dtype=np.bool_)
    if mask.shape != (action_dim,):
        raise ValueError(
            f"Expected environment action mask shape ({action_dim},), "
            f"got {mask.shape}."
        )
    if not mask.any():
        raise ValueError("Environment action mask contains no valid actions.")
    return mask


def collect_episode(
    env,
    wm,
    actor,
    buffer,
    max_steps,
    action_dim=ACTION_DIM,
    device=None,
    random_actions=False,
    seed=None,
):
    """Collect one episode through the real Dreamer posterior/action path.

    The observation is encoded and passed through ``rssm.obs_step`` before
    every action. The exact integer selected from the masked one-hot action is
    both sent to the environment and stored in replay.
    """
    device = device or next(wm.parameters()).device
    obs, _ = _reset_env(env, seed=seed)
    action_mask = _get_action_mask(env, action_dim)

    h, s = wm.rssm.init_state(1, device)
    previous_action = torch.zeros(1, action_dim, device=device)
    obs_list = [obs]
    action_list, reward_list, continuation_list = [], [], []

    with torch.no_grad():
        for _ in range(max_steps):
            obs_tensor = torch.as_tensor(obs, device=device).unsqueeze(0)
            embed = wm.encoder(obs_tensor)
            h, s, _, _ = wm.rssm.obs_step(
                h_prev=h,
                s_prev=s,
                a_prev=previous_action,
                obs_embed=embed,
            )

            if random_actions:
                action_index = select_random_action(action_mask)
            else:
                action_index = select_env_action(
                    actor,
                    h,
                    s,
                    action_mask,
                    device=device,
                )

            action_onehot = F.one_hot(
                torch.tensor([action_index], device=device),
                num_classes=action_dim,
            ).float()
            next_obs, reward, terminated, truncated, _ = _step_env(
                env, action_index
            )

            obs_list.append(next_obs)
            action_list.append(action_index)
            reward_list.append(reward)
            # A time-limit truncation ends collection but is not a true
            # terminal target. The artificial collector cap is treated the
            # same way by leaving continuation at one.
            continuation_list.append(0.0 if terminated else 1.0)

            previous_action = action_onehot
            obs = next_obs
            if terminated or truncated:
                break

    buffer.add_episode(
        obs_list,
        action_list,
        reward_list,
        action_mask=action_mask,
        continuation_list=continuation_list,
    )
    return float(np.sum(reward_list))


def train_wm(buffer, wm, wm_opt, settings):
    obs_np, action_np, reward_np, continue_np, _ = buffer.sample_sequence(
        batch_size=settings.batch_size,
        seq_len=settings.seq_len,
    )

    obs = torch.from_numpy(obs_np).to(settings.device)
    action = F.one_hot(
        torch.from_numpy(action_np).long(),
        num_classes=settings.action_dim,
    ).float().to(settings.device)
    rewards = torch.from_numpy(reward_np).float().to(settings.device)
    continues = torch.from_numpy(continue_np).float().to(settings.device).unsqueeze(-1)

    losses = wm.compute_loss(
        obs_seq=obs,
        action_seq=action,
        reward_seq=rewards,
        continue_seq=continues,
    )
    wm_opt.zero_grad()
    losses["total_loss"].backward()
    torch.nn.utils.clip_grad_norm_(wm.parameters(), settings.grad_clip)
    wm_opt.step()
    return losses


def train_actor_critic(
    buffer,
    wm,
    actor,
    critic,
    target_critic,
    a_opt,
    c_opt,
    settings,
):
    # The World Model was optimized in the preceding phase. Clear those
    # gradients so Actor-Critic optimization cannot leave stale gradients
    # looking like policy-training gradients.
    wm.zero_grad(set_to_none=True)

    obs_np, action_np, _, _, mask_np = buffer.sample_sequence(
        batch_size=settings.batch_size,
        seq_len=settings.seq_len,
    )
    obs = torch.from_numpy(obs_np).to(settings.device)
    action = F.one_hot(
        torch.from_numpy(action_np).long(),
        num_classes=settings.action_dim,
    ).float().to(settings.device)
    action_masks = torch.from_numpy(mask_np).to(settings.device)

    with torch.no_grad():
        wm_out = wm.observe(obs, action)
    start_h = wm_out["h_seq"].reshape(-1, settings.hidden_dim)
    start_s = wm_out["s_seq"].reshape(-1, settings.s_dim)
    # ``reshape(-1, ...)`` flattens each B,T block in row-major order, so the
    # episode mask is repeated once for every valid imagination start.
    start_masks = action_masks.repeat_interleave(settings.seq_len, dim=0)

    rollout = imagine_rollout(
        wm,
        actor,
        start_h,
        start_s,
        action_mask=start_masks,
        horizon=settings.horizon,
    )
    actor_loss, critic_loss = compute_loss(
        wm,
        actor,
        critic,
        target_critic,
        wm.twohot,
        rollout=rollout,
        entropy_coef=settings.entropy_coef,
        lam=settings.lam,
    )
    a_opt.zero_grad()
    c_opt.zero_grad()
    (actor_loss + critic_loss).backward()
    torch.nn.utils.clip_grad_norm_(actor.parameters(), settings.grad_clip)
    torch.nn.utils.clip_grad_norm_(critic.parameters(), settings.grad_clip)
    a_opt.step()
    c_opt.step()

    update_target(critic, target_critic, settings.tau)
    return actor_loss, critic_loss


def _make_envs(settings, games):
    if settings.env_mode == "atari":
        from envs.atari import ACTION_DIM as ATARI_ACTION_DIM, GAMES, make_atari

        if settings.action_dim != ATARI_ACTION_DIM:
            raise ValueError(
                f"Atari requires action_dim={ATARI_ACTION_DIM}, "
                f"got {settings.action_dim}."
            )
        if not games:
            raise ValueError("At least one Atari game must be configured.")
        unknown = sorted(set(games) - set(GAMES))
        if unknown:
            raise ValueError(f"Unknown Atari games: {unknown}")
        return {game: make_atari(game) for game in games}

    if settings.env_mode == "crafter":
        import gym
        import crafter

        return {"crafter": gym.make("CrafterReward-v1")}

    raise ValueError(f"Unknown env_mode '{settings.env_mode}'.")


def train(
    settings=None,
    total_steps=None,
    warmup_episodes=None,
    collect_every=None,
    games=None,
    checkpoint_dir=None,
    cpu_threads=None,
):
    """Train shared Dreamer components with round-robin environment scheduling.

    The optional arguments make this function convenient to call from a
    Kaggle notebook while retaining the original programmatic API.
    """
    settings = settings or Config()
    configure_cpu_threads(cpu_threads)
    total_steps = settings.total_steps if total_steps is None else total_steps
    warmup_episodes = (
        settings.warmup_episodes if warmup_episodes is None else warmup_episodes
    )
    collect_every = settings.collect_every if collect_every is None else collect_every
    checkpoint_dir = (
        default_checkpoint_dir() if checkpoint_dir is None else Path(checkpoint_dir)
    )
    selected_games = (
        ("crafter",)
        if settings.env_mode == "crafter" and games is None
        else tuple(games or settings.atari_games)
    )
    settings.validate(games=selected_games)
    if total_steps < 0 or warmup_episodes < 0 or collect_every <= 0:
        raise ValueError(
            "total_steps and warmup_episodes must be non-negative, and "
            "collect_every must be positive."
        )
    print(
        f"Training on {settings.device}; games={', '.join(selected_games)}; "
        f"gradient_steps={total_steps}"
    )
    np.random.seed(settings.seed)
    torch.manual_seed(settings.seed)

    wm, actor, critic, target_critic = build_agent(settings)
    buffer = ReplayBuffer(
        obs_shape=OBS_SHAPE,
        max_episodes=settings.max_episodes,
        max_steps=settings.max_steps,
        action_dim=settings.action_dim,
    )
    wm_opt = torch.optim.Adam(wm.parameters(), lr=settings.wm_lr)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=settings.a_lr)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=settings.c_lr)

    envs = _make_envs(settings, selected_games)
    episode_index = 0
    returns_log = []
    last_return = 0.0

    try:
        for _ in range(warmup_episodes):
            game = selected_games[episode_index % len(selected_games)]
            last_return = collect_episode(
                envs[game], wm, actor, buffer, settings.max_steps,
                action_dim=settings.action_dim, device=settings.device,
                random_actions=True, seed=settings.seed + episode_index,
            )
            episode_index += 1
            returns_log.append(last_return)

        for step in tqdm(range(total_steps)):
            if step % collect_every == 0:
                game = selected_games[episode_index % len(selected_games)]
                last_return = collect_episode(
                    envs[game], wm, actor, buffer, settings.max_steps,
                    action_dim=settings.action_dim, device=settings.device,
                    random_actions=False, seed=settings.seed + episode_index,
                )
                episode_index += 1
                returns_log.append(last_return)

            wm_losses = train_wm(buffer, wm, wm_opt, settings)
            actor_loss, critic_loss = train_actor_critic(
                buffer, wm, actor, critic, target_critic,
                actor_opt, critic_opt, settings,
            )

            if step % settings.log_every == 0:
                print(
                    f"step {step}: wm={wm_losses['total_loss'].item():.2f} "
                    f"L_a={actor_loss.item():.3f} "
                    f"L_c={critic_loss.item():.3f} ret={last_return:.1f}"
                )

            if step % settings.save_every == 0:
                save_checkpoints(checkpoint_dir, wm, actor, critic)
    finally:
        for env in envs.values():
            env.close()

    # Always leave a usable checkpoint in /kaggle/working, even when the run
    # ends before the next periodic save interval.
    save_checkpoints(checkpoint_dir, wm, actor, critic)
    return returns_log


def smoke_test(checkpoint_dir=None):
    """Short CPU-friendly path that exercises all six Atari environments."""
    settings = Config(
        total_steps=1,
        warmup_episodes=6,
        collect_every=1,
        max_episodes=8,
        max_steps=2,
        seq_len=2,
        batch_size=1,
        horizon=1,
        imagine_horizon=1,
        log_every=1,
        save_every=10_000,
        env_mode="atari",
    )
    returns = train(settings, checkpoint_dir=checkpoint_dir)
    print(f"Atari smoke test passed; collected {len(returns)} episodes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run one short masked-training pass across all six Atari games.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Number of gradient steps; default comes from Config (100).",
    )
    parser.add_argument(
        "--warmup-episodes",
        type=int,
        default=None,
        help="Random episodes collected before training; default is one per game.",
    )
    parser.add_argument(
        "--collect-every",
        type=int,
        default=None,
        help="Collect a new episode every N gradient steps.",
    )
    parser.add_argument(
        "--games",
        nargs="+",
        choices=DEFAULT_ATARI_GAMES,
        default=None,
        help="Subset of Atari games; default is all six games in round-robin order.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Maximum environment steps per collected episode.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Training batch size.",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=None,
        help="Replay sequence length.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        default=None,
        help="Output directory; defaults to /kaggle/working/checkpoint on Kaggle.",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=None,
        help="Explicit PyTorch CPU thread count when running without a GPU.",
    )
    args = parser.parse_args()
    if args.smoke_test:
        smoke_test(checkpoint_dir=args.checkpoint_dir)
    else:
        config_kwargs = {
            name: value
            for name, value in {
                "max_steps": args.max_steps,
                "batch_size": args.batch_size,
                "seq_len": args.seq_len,
                "seed": args.seed,
            }.items()
            if value is not None
        }
        settings = Config(**config_kwargs)
        train(
            settings,
            total_steps=args.steps,
            warmup_episodes=args.warmup_episodes,
            collect_every=args.collect_every,
            games=args.games,
            checkpoint_dir=args.checkpoint_dir,
            cpu_threads=args.cpu_threads,
        )
