import argparse
import csv
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import OneHotCategorical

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
from utils.action_selection import select_env_action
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


LOG_FIELDS = (
    "timestamp",
    "event",
    "step",
    "evaluation_percent",
    "episode",
    "game",
    "return",
    "episode_length",
    "wm_loss",
    "actor_loss",
    "critic_loss",
    "collection_seconds",
    "update_seconds",
    "environment_steps_per_second",
    "updates_per_second",
    "average_reward",
    "valid_action_rate",
    "invalid_actions",
    "device",
    "gpu_count",
    "parallel_collectors",
)


class TrainingLogger:
    """Write machine-readable metrics and concise human-readable progress."""

    def __init__(self, path, device, parallel_collectors, gpu_count=1):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=LOG_FIELDS)
        self._writer.writeheader()
        self.device = str(device)
        self.gpu_count = int(gpu_count)
        self.parallel_collectors = int(parallel_collectors)

    def log(self, event, **values):
        row = {field: "" for field in LOG_FIELDS}
        row.update(values)
        row["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        row["event"] = event
        row["device"] = self.device
        row["gpu_count"] = self.gpu_count
        row["parallel_collectors"] = self.parallel_collectors
        self._writer.writerow(row)
        self._file.flush()

    def close(self):
        self._file.close()


class _WorldModelLossForward(nn.Module):
    """Expose WorldModel.compute_loss through DataParallel.forward."""

    def __init__(self, world_model):
        super().__init__()
        self.world_model = world_model

    def forward(self, obs_seq, action_seq, reward_seq, continue_seq):
        losses = self.world_model.compute_loss(
            obs_seq, action_seq, reward_seq, continue_seq
        )
        # Make scalar losses one-element tensors before DataParallel gathers
        # them. This avoids the scalar-gather warning and preserves the same
        # mean loss after reduction in train_wm().
        return {
            name: value.reshape(1) if value.ndim == 0 else value
            for name, value in losses.items()
        }


class _ActorLogitsForward(nn.Module):
    """Return tensors so DataParallel can gather actor outputs."""

    def __init__(self, actor):
        super().__init__()
        self.actor = actor

    def forward(self, h, s, action_mask):
        return self.actor._masked_logits(h, s, action_mask)


class _ParallelMaskedActor(nn.Module):
    """Rebuild the masked categorical distribution after multi-GPU gather."""

    def __init__(self, actor, device_ids):
        super().__init__()
        self.logits = nn.DataParallel(
            _ActorLogitsForward(actor), device_ids=device_ids
        )

    def forward(self, h, s, action_mask):
        return OneHotCategorical(logits=self.logits(h, s, action_mask))


def build_multi_gpu_models(settings, wm, actor, critic, target_critic):
    """Create DataParallel forward paths when multiple CUDA devices exist.

    The original model objects remain the optimizer/checkpoint owners. The
    wrappers only parallelize tensor-producing forward calls, which avoids
    trying to gather Python distribution objects or RSSM state containers.
    """
    if torch.device(settings.device).type != "cuda":
        return None, actor, critic, target_critic, None

    gpu_count = torch.cuda.device_count()
    if gpu_count < 2:
        return None, actor, critic, target_critic, None

    device_ids = list(range(gpu_count))
    wm_loss = nn.DataParallel(
        _WorldModelLossForward(wm), device_ids=device_ids
    )
    actor_policy = _ParallelMaskedActor(actor, device_ids)
    critic_policy = nn.DataParallel(critic, device_ids=device_ids)
    target_policy = nn.DataParallel(target_critic, device_ids=device_ids)
    return wm_loss, actor_policy, critic_policy, target_policy, gpu_count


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
    return_episode=False,
    deterministic=False,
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
    rng = np.random.default_rng(seed)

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
                # Use an episode-local generator so parallel collectors do
                # not contend for NumPy's process-global random state.
                valid_actions = np.flatnonzero(action_mask)
                action_index = int(rng.choice(valid_actions))
            else:
                action_index = select_env_action(
                    actor,
                    h,
                    s,
                    action_mask,
                    device=device,
                    deterministic=deterministic,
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

    episode_return = float(np.sum(reward_list))
    if buffer is not None:
        buffer.add_episode(
            obs_list,
            action_list,
            reward_list,
            action_mask=action_mask,
            continuation_list=continuation_list,
        )

    if return_episode:
        return episode_return, {
            "observations": obs_list,
            "actions": action_list,
            "rewards": reward_list,
            "continuations": continuation_list,
            "action_mask": action_mask,
        }
    return episode_return


def collect_episode_batch(
    envs,
    games,
    wm,
    actor,
    buffer,
    max_steps,
    action_dim,
    device,
    random_actions,
    first_episode_index,
    executor=None,
):
    """Collect independent game episodes, optionally in parallel.

    Each game owns its environment. Rollouts return episode data to the main
    thread, where replay-buffer writes happen sequentially. This keeps the
    circular buffer and optimizer state single-owner while allowing Atari
    stepping and read-only policy/world-model inference to overlap.
    """
    if not games:
        return []
    if len(set(games)) != len(games):
        raise ValueError("A parallel collection batch cannot reuse an environment.")

    def collect(game, episode_index):
        return collect_episode(
            envs[game],
            wm,
            actor,
            None,
            max_steps,
            action_dim=action_dim,
            device=device,
            random_actions=random_actions,
            seed=episode_index,
            return_episode=True,
        )

    if executor is None:
        collected = [
            collect(game, first_episode_index + offset)
            for offset, game in enumerate(games)
        ]
    else:
        futures = [
            executor.submit(collect, game, first_episode_index + offset)
            for offset, game in enumerate(games)
        ]
        collected = [future.result() for future in futures]

    stats = []
    for game, (episode_return, episode) in zip(games, collected):
        buffer.add_episode(
            episode["observations"],
            episode["actions"],
            episode["rewards"],
            action_mask=episode["action_mask"],
            continuation_list=episode["continuations"],
        )
        stats.append(
            {
                "game": game,
                "return": episode_return,
                "length": len(episode["actions"]),
            }
        )
    return stats


def evaluate_all_games(
    settings, wm, actor, step, eval_steps, logger, evaluation_percent=None
):
    """Run one deterministic, mask-safe episode in every Atari game."""
    if settings.env_mode != "atari":
        return []

    games = tuple(settings.atari_games)
    eval_envs = _make_envs(settings, games)
    results = []
    wm_training = wm.training
    actor_training = actor.training
    wm.eval()
    actor.eval()
    try:
        for offset, game in enumerate(games):
            episode_return, episode = collect_episode(
                eval_envs[game],
                wm,
                actor,
                None,
                eval_steps,
                action_dim=settings.action_dim,
                device=settings.device,
                random_actions=False,
                seed=settings.seed + step + offset,
                return_episode=True,
                deterministic=True,
            )
            actions = np.asarray(episode["actions"], dtype=np.int64)
            mask = episode["action_mask"]
            valid_action_rate = (
                float(np.mean(mask[actions])) if len(actions) else 1.0
            )
            episode_length = len(actions)
            average_reward = (
                episode_return / episode_length if episode_length else 0.0
            )
            result = {
                "game": game,
                "return": episode_return,
                "length": episode_length,
                "average_reward": average_reward,
                "valid_action_rate": valid_action_rate,
                "invalid_actions": int(episode_length * (1.0 - valid_action_rate)),
            }
            results.append(result)
            logger.log(
                "evaluation",
                step=step,
                game=game,
                episode_length=episode_length,
                **{
                    "evaluation_percent": evaluation_percent,
                    "return": episode_return,
                    "average_reward": average_reward,
                    "valid_action_rate": valid_action_rate,
                    "invalid_actions": result["invalid_actions"],
                },
            )
            print(
                f"EVAL {evaluation_percent if evaluation_percent is not None else '?':>3}% "
                f"({step:>6}) | {game:<14} | reward {episode_return:>8.2f} | "
                f"avg {average_reward:>7.3f} | steps {episode_length:>4} | "
                f"valid actions {valid_action_rate * 100:>6.2f}%"
            )
    finally:
        if wm_training:
            wm.train()
        if actor_training:
            actor.train()
        for env in eval_envs.values():
            env.close()
    return results


def train_wm(buffer, wm, wm_opt, settings, wm_loss_model=None):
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

    if wm_loss_model is None:
        losses = wm.compute_loss(
            obs_seq=obs,
            action_seq=action,
            reward_seq=rewards,
            continue_seq=continues,
        )
    else:
        losses = wm_loss_model(obs, action, rewards, continues)
        # DataParallel gathers scalar losses into one value per GPU.
        losses = {
            name: value.mean() if value.ndim else value
            for name, value in losses.items()
        }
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
    actor_policy=None,
    critic_policy=None,
    target_critic_policy=None,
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
    actor_policy = actor if actor_policy is None else actor_policy
    critic_policy = critic if critic_policy is None else critic_policy
    target_critic_policy = (
        target_critic
        if target_critic_policy is None
        else target_critic_policy
    )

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
        actor_policy,
        critic_policy,
        target_critic_policy,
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
    collect_workers=1,
    log_file=None,
    eval_steps=None,
):
    """Train shared Dreamer components with round-robin environment scheduling.

    The optional arguments make this function convenient to call from a
    Kaggle notebook while retaining the original programmatic API. Rollout
    collection is intentionally sequential; CUDA parallelism is applied to
    model forward/backward work instead of sharing one model across threads.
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
    collect_workers = int(collect_workers)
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
    if collect_workers != 1:
        raise ValueError(
            "collect_workers is no longer used for training; leave it at 1. "
            "Multiple CUDA GPUs are used automatically for model updates."
        )
    eval_steps = settings.max_steps if eval_steps is None else int(eval_steps)
    if eval_steps <= 0:
        raise ValueError("eval_steps must be positive.")
    evaluation_milestones = {0: 0} if total_steps == 0 else {
        max(1, int(np.ceil(total_steps * percent / 100.0))): percent
        for percent in range(10, 101, 10)
    }
    log_file = (
        checkpoint_dir / "training_log.csv"
        if log_file is None
        else Path(log_file)
    )
    print(
        f"Training on {settings.device}; games={', '.join(selected_games)}; "
        f"gradient_steps={total_steps}; collectors={collect_workers}"
    )
    if total_steps > 0:
        schedule = ", ".join(
            f"{percent}%=step {max(1, int(np.ceil(total_steps * percent / 100.0)))}"
            for percent in range(10, 101, 10)
        )
        print(f"Evaluation schedule: {schedule}")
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
    wm_loss_model, actor_policy, critic_policy, target_critic_policy, gpu_count = (
        build_multi_gpu_models(settings, wm, actor, critic, target_critic)
    )
    if gpu_count is not None:
        print(f"Using DataParallel across {gpu_count} CUDA GPUs.")

    logger = TrainingLogger(
        log_file,
        settings.device,
        collect_workers,
        gpu_count=1 if gpu_count is None else gpu_count,
    )
    logger.log("run_start", step=0, game="|".join(selected_games))
    envs = {}
    episode_index = 0
    returns_log = []
    last_return = 0.0
    last_collection_seconds = 0.0
    last_environment_steps_per_second = 0.0
    run_start = time.perf_counter()

    def collect_games(game_batch, random_actions, step):
        nonlocal episode_index, last_return
        nonlocal last_collection_seconds, last_environment_steps_per_second
        collection_start = time.perf_counter()
        stats = collect_episode_batch(
            envs,
            game_batch,
            wm,
            actor,
            buffer,
            settings.max_steps,
            settings.action_dim,
            settings.device,
            random_actions,
            settings.seed + episode_index,
            executor=None,
        )
        last_collection_seconds = time.perf_counter() - collection_start
        episode_index += len(stats)
        last_environment_steps_per_second = (
            sum(item["length"] for item in stats) / last_collection_seconds
            if last_collection_seconds > 0
            else 0.0
        )
        for item in stats:
            last_return = item["return"]
            returns_log.append(last_return)
            logger.log(
                "episode",
                step=step,
                episode=episode_index,
                game=item["game"],
                **{
                    "return": item["return"],
                    "episode_length": item["length"],
                    "collection_seconds": last_collection_seconds,
                    "environment_steps_per_second": (
                        item["length"] / last_collection_seconds
                        if last_collection_seconds > 0
                        else 0.0
                    ),
                },
            )
            print(
                f"episode {episode_index:>5} | {item['game']:<14} | "
                f"return {item['return']:>8.2f} | steps {item['length']:>4} | "
                f"collect {last_collection_seconds:>6.2f}s | "
                f"env {last_environment_steps_per_second:>7.1f} steps/s"
            )

    try:
        envs = _make_envs(settings, selected_games)

        while episode_index < warmup_episodes:
            batch_games = [selected_games[episode_index % len(selected_games)]]
            collect_games(batch_games, random_actions=True, step=0)

        for step in tqdm(range(total_steps)):
            update_start = time.perf_counter()
            if step % collect_every == 0:
                batch_games = [selected_games[episode_index % len(selected_games)]]
                collect_games(batch_games, random_actions=False, step=step)

            wm_losses = train_wm(
                buffer, wm, wm_opt, settings, wm_loss_model=wm_loss_model
            )
            actor_loss, critic_loss = train_actor_critic(
                buffer, wm, actor, critic, target_critic,
                actor_opt, critic_opt, settings,
                actor_policy=actor_policy,
                critic_policy=critic_policy,
                target_critic_policy=target_critic_policy,
            )
            update_seconds = time.perf_counter() - update_start
            wm_loss = float(wm_losses["total_loss"].detach().cpu().item())
            actor_loss_value = float(actor_loss.detach().cpu().item())
            critic_loss_value = float(critic_loss.detach().cpu().item())
            updates_per_second = 1.0 / update_seconds if update_seconds > 0 else 0.0
            logger.log(
                "train_step",
                step=step,
                episode=episode_index,
                **{
                    "return": last_return,
                    "wm_loss": wm_loss,
                    "actor_loss": actor_loss_value,
                    "critic_loss": critic_loss_value,
                    "collection_seconds": last_collection_seconds,
                    "update_seconds": update_seconds,
                    "environment_steps_per_second": last_environment_steps_per_second,
                    "updates_per_second": updates_per_second,
                },
            )

            if step % settings.log_every == 0:
                print(
                    f"step {step:>6}/{total_steps} | wm {wm_loss:>8.3f} | "
                    f"actor {actor_loss_value:>8.3f} | critic {critic_loss_value:>8.3f} | "
                    f"return {last_return:>8.2f} | update {update_seconds:>6.2f}s | "
                    f"{updates_per_second:>6.2f} updates/s | "
                    f"elapsed {(time.perf_counter() - run_start) / 60:>7.1f} min"
                )

            if step % settings.save_every == 0:
                save_checkpoints(checkpoint_dir, wm, actor, critic)
            completed_step = step + 1
            if completed_step in evaluation_milestones:
                evaluate_all_games(
                    settings,
                    wm,
                    actor,
                    completed_step,
                    eval_steps,
                    logger,
                    evaluation_percent=evaluation_milestones[completed_step],
                )
                save_checkpoints(checkpoint_dir, wm, actor, critic)
        if total_steps == 0:
            evaluate_all_games(
                settings,
                wm,
                actor,
                0,
                eval_steps,
                logger,
                evaluation_percent=0,
            )
        logger.log("run_end", step=total_steps, episode=episode_index)
    finally:
        for env in envs.values():
            env.close()
        logger.close()

    # Always leave a usable checkpoint in /kaggle/working, even when the run
    # ends before the next periodic save interval.
    save_checkpoints(checkpoint_dir, wm, actor, critic)
    return returns_log


def smoke_test(checkpoint_dir=None, log_file=None):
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
    returns = train(
        settings,
        checkpoint_dir=checkpoint_dir,
        log_file=log_file,
    )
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
    parser.add_argument(
        "--log-file",
        default=None,
        help="CSV metrics path; defaults to <checkpoint-dir>/training_log.csv.",
    )
    parser.add_argument(
        "--eval-steps",
        type=int,
        default=None,
        help="Maximum steps per evaluation episode; default is --max-steps.",
    )
    args = parser.parse_args()
    if args.smoke_test:
        smoke_test(
            checkpoint_dir=args.checkpoint_dir,
            log_file=args.log_file,
        )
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
            log_file=args.log_file,
            eval_steps=args.eval_steps,
        )
