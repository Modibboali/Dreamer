import numpy as np


class ReplayBuffer:
    """Fixed-capacity circular buffer of complete episodes."""

    def __init__(self, obs_shape=(64, 64, 3), max_episodes=100,
                 max_steps=500, action_dim=18):
        if max_episodes <= 0:
            raise ValueError("max_episodes must be positive.")
        if max_steps <= 0:
            raise ValueError("max_steps must be positive.")
        if action_dim != 18:
            raise ValueError(f"action_dim must be 18, got {action_dim}.")

        self.obs_shape = tuple(obs_shape)
        self.max_episodes = int(max_episodes)
        self.max_steps = int(max_steps)
        self.action_dim = int(action_dim)

        self.observations = np.zeros(
            (self.max_episodes, self.max_steps + 1, *self.obs_shape),
            dtype=np.uint8,
        )
        self.actions = np.zeros(
            (self.max_episodes, self.max_steps), dtype=np.int64
        )
        self.rewards = np.zeros(
            (self.max_episodes, self.max_steps), dtype=np.float32
        )
        self.continue_pred = np.zeros(
            (self.max_episodes, self.max_steps), dtype=np.float32
        )
        self.episode_lengths = np.zeros(
            self.max_episodes, dtype=np.int64
        )
        self.action_masks = np.zeros(
            (self.max_episodes, self.action_dim), dtype=np.bool_
        )

        # ``insert_index`` always identifies the next slot to overwrite.
        # ``occupied`` distinguishes unused slots from short valid episodes.
        self.occupied = np.zeros(self.max_episodes, dtype=np.bool_)
        self.insert_index = 0
        self.num_episodes = 0

    def _validate_episode(self, obs_list, action_list, reward_list,
                          action_mask, done_list, continuation_list):
        T = len(action_list)
        if T == 0:
            raise ValueError("Cannot add an empty episode.")
        if T > self.max_steps:
            raise ValueError(
                f"Episode has {T} actions, maximum is {self.max_steps}."
            )
        if len(obs_list) != T + 1:
            raise ValueError(
                f"Expected {T + 1} observations for {T} actions, "
                f"got {len(obs_list)}."
            )
        if len(reward_list) != T:
            raise ValueError("Actions and rewards must have the same length.")

        mask = np.asarray(action_mask, dtype=np.bool_)
        if mask.shape != (self.action_dim,):
            raise ValueError(
                f"Expected action mask shape ({self.action_dim},), "
                f"got {mask.shape}."
            )
        if not mask.any():
            raise ValueError("An episode action mask must allow an action.")

        actions = np.asarray(action_list, dtype=np.int64)
        if np.any(actions < 0) or np.any(actions >= self.action_dim):
            raise ValueError("Episode contains an out-of-range action index.")
        if np.any(~mask[actions]):
            raise ValueError("Episode contains an action invalid for its mask.")

        if continuation_list is not None:
            if len(continuation_list) != T:
                raise ValueError(
                    "Actions and continuation values must have the same length."
                )
            continuation = np.asarray(continuation_list, dtype=np.float32)
            if np.any((continuation < 0.0) | (continuation > 1.0)):
                raise ValueError("Continuation values must be in [0, 1].")
        elif done_list is not None:
            if len(done_list) != T:
                raise ValueError(
                    "Actions and done values must have the same length."
                )
            continuation = 1.0 - np.asarray(done_list, dtype=np.float32)
        else:
            continuation = np.ones(T, dtype=np.float32)

        return (
            np.asarray(obs_list, dtype=np.uint8),
            actions,
            np.asarray(reward_list, dtype=np.float32),
            continuation,
            mask,
        )

    def add_episode(self, obs_list, action_list, reward_list, done_list=None,
                    action_mask=None, continuation_list=None):
        if action_mask is None:
            # Backwards-compatible path for non-Atari callers. Atari
            # collection always passes the environment-provided mask.
            action_mask = np.ones(self.action_dim, dtype=np.bool_)

        obs, actions, rewards, continuation, mask = self._validate_episode(
            obs_list,
            action_list,
            reward_list,
            action_mask,
            done_list,
            continuation_list,
        )

        idx = self.insert_index
        # Clear the slot first so no tail data from the replaced episode can
        # be observed if the slot is later inspected or saved.
        self.observations[idx].fill(0)
        self.actions[idx].fill(0)
        self.rewards[idx].fill(0)
        self.continue_pred[idx].fill(0)
        self.episode_lengths[idx] = 0
        self.action_masks[idx].fill(False)

        T = len(actions)
        self.observations[idx, :T + 1] = obs
        self.actions[idx, :T] = actions
        self.rewards[idx, :T] = rewards
        self.continue_pred[idx, :T] = continuation
        self.episode_lengths[idx] = T
        self.action_masks[idx] = mask
        self.occupied[idx] = True

        if self.num_episodes < self.max_episodes:
            self.num_episodes += 1
        self.insert_index = (idx + 1) % self.max_episodes

    def sample_sequence(self, batch_size=50, seq_len=50):
        if self.num_episodes == 0:
            raise ValueError("Cannot sample from an empty replay buffer.")
        if seq_len <= 0:
            raise ValueError("seq_len must be positive.")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        valid_episodes = np.flatnonzero(
            self.occupied[:self.max_episodes]
            & (self.episode_lengths[:self.max_episodes] >= seq_len)
        )
        if len(valid_episodes) == 0:
            raise ValueError(
                f"No stored episode is long enough for seq_len={seq_len}."
            )

        obs_batch = np.zeros(
            (batch_size, seq_len + 1, *self.obs_shape), dtype=np.uint8
        )
        action_batch = np.zeros(
            (batch_size, seq_len), dtype=np.int64
        )
        reward_batch = np.zeros(
            (batch_size, seq_len), dtype=np.float32
        )
        continue_batch = np.zeros(
            (batch_size, seq_len), dtype=np.float32
        )
        mask_batch = np.zeros(
            (batch_size, self.action_dim), dtype=np.bool_
        )

        for batch_index in range(batch_size):
            episode_index = int(np.random.choice(valid_episodes))
            max_start = self.episode_lengths[episode_index] - seq_len
            start = np.random.randint(0, max_start + 1)
            end = start + seq_len

            obs_batch[batch_index] = self.observations[
                episode_index, start:end + 1
            ]
            action_batch[batch_index] = self.actions[
                episode_index, start:end
            ]
            reward_batch[batch_index] = self.rewards[
                episode_index, start:end
            ]
            continue_batch[batch_index] = self.continue_pred[
                episode_index, start:end
            ]
            mask_batch[batch_index] = self.action_masks[episode_index]

        return (
            obs_batch,
            action_batch,
            reward_batch,
            continue_batch,
            mask_batch,
        )

    def save(self, path):
        occupied_indices = np.flatnonzero(self.occupied)
        np.savez(
            path,
            observations=self.observations[occupied_indices],
            actions=self.actions[occupied_indices],
            rewards=self.rewards[occupied_indices],
            continue_=self.continue_pred[occupied_indices],
            episode_lengths=self.episode_lengths[occupied_indices],
            action_masks=self.action_masks[occupied_indices],
            occupied=self.occupied,
            occupied_indices=occupied_indices,
            num_episodes=self.num_episodes,
            insert_index=self.insert_index,
            max_episodes=self.max_episodes,
            max_steps=self.max_steps,
            action_dim=self.action_dim,
            obs_shape=np.asarray(self.obs_shape, dtype=np.int64),
        )
        print(f"Saved {self.num_episodes} episodes to {path}")

    def load(self, path):
        with np.load(path, allow_pickle=False) as data:
            required = {
                "observations", "actions", "rewards", "continue_",
                "episode_lengths", "action_masks", "occupied",
                "occupied_indices",
                "num_episodes", "insert_index", "max_episodes",
                "max_steps", "action_dim", "obs_shape",
            }
            missing = sorted(required - set(data.files))
            if missing:
                raise ValueError(
                    f"Replay file is missing circular-buffer fields: {missing}"
                )

            saved_capacity = int(data["max_episodes"])
            saved_max_steps = int(data["max_steps"])
            saved_action_dim = int(data["action_dim"])
            saved_obs_shape = tuple(int(x) for x in data["obs_shape"])
            if saved_capacity != self.max_episodes:
                raise ValueError(
                    f"Replay capacity mismatch: file={saved_capacity}, "
                    f"buffer={self.max_episodes}."
                )
            if saved_max_steps != self.max_steps:
                raise ValueError(
                    f"Replay max_steps mismatch: file={saved_max_steps}, "
                    f"buffer={self.max_steps}."
                )
            if saved_action_dim != self.action_dim:
                raise ValueError(
                    f"Replay action_dim mismatch: file={saved_action_dim}, "
                    f"buffer={self.action_dim}."
                )
            if saved_obs_shape != self.obs_shape:
                raise ValueError(
                    f"Replay observation shape mismatch: file={saved_obs_shape}, "
                    f"buffer={self.obs_shape}."
                )

            num_episodes = int(data["num_episodes"])
            insert_index = int(data["insert_index"])
            if not 0 <= num_episodes <= self.max_episodes:
                raise ValueError("Invalid saved num_episodes.")
            if not 0 <= insert_index < self.max_episodes:
                raise ValueError("Invalid saved insert_index.")

            expected = {
                "observations": (num_episodes, *self.observations.shape[1:]),
                "actions": (num_episodes, *self.actions.shape[1:]),
                "rewards": (num_episodes, *self.rewards.shape[1:]),
                "continue_": (num_episodes, *self.continue_pred.shape[1:]),
                "episode_lengths": (num_episodes,),
                "action_masks": (num_episodes, self.action_dim),
                "occupied": self.occupied.shape,
                "occupied_indices": (num_episodes,),
            }
            for name, shape in expected.items():
                if data[name].shape != shape:
                    raise ValueError(
                        f"Replay field '{name}' has shape {data[name].shape}; "
                        f"expected {shape}."
                    )

            occupied = data["occupied"].astype(np.bool_)
            occupied_indices = np.asarray(data["occupied_indices"], dtype=np.int64)
            expected_indices = np.flatnonzero(occupied)
            if not np.array_equal(occupied_indices, expected_indices):
                raise ValueError("Saved occupied indices do not match occupancy.")

            self.observations.fill(0)
            self.actions.fill(0)
            self.rewards.fill(0)
            self.continue_pred.fill(0)
            self.episode_lengths.fill(0)
            self.action_masks.fill(False)
            self.occupied[...] = occupied
            self.observations[occupied_indices] = data["observations"]
            self.actions[occupied_indices] = data["actions"]
            self.rewards[occupied_indices] = data["rewards"]
            self.continue_pred[occupied_indices] = data["continue_"]
            self.episode_lengths[occupied_indices] = data["episode_lengths"]
            self.action_masks[occupied_indices] = data["action_masks"]
            self.num_episodes = num_episodes
            self.insert_index = insert_index

            if int(self.occupied.sum()) != self.num_episodes:
                raise ValueError(
                    "Saved occupied slots do not match num_episodes."
                )
            if np.any(self.episode_lengths[~self.occupied] != 0):
                raise ValueError("Unused replay slots contain episode lengths.")

        print(f"Loaded {self.num_episodes} episodes from {path}")

    def __len__(self):
        return self.num_episodes
