import numpy as np

class ReplayBuffer:
    def __init__(self,obs_shape=(64,64,3),max_episodes=100,max_steps=500,
                 action_dim=18):
        self.obs_shape=obs_shape
        self.max_episodes=max_episodes
        self.max_steps=max_steps
        self.action_dim=action_dim

        self.observations=np.zeros(
            (self.max_episodes,self.max_steps+1,*self.obs_shape),dtype=np.uint8
        )

        self.actions=np.zeros(
            (self.max_episodes,self.max_steps),dtype=np.int64
        )

        # The action mask is static within an episode, so keep one copy per
        # episode rather than repeating it for every timestep.
        self.action_masks=np.zeros(
            (self.max_episodes,self.action_dim),dtype=np.bool_
        )

        self.rewards=np.zeros(
            (self.max_episodes,self.max_steps),dtype=np.float32
        )

        self.episode_lengths=np.zeros(
            self.max_episodes,dtype=np.int64
        )

        self.continue_pred=np.zeros(
            (self.max_episodes,self.max_steps),dtype=np.float32
        )

        self.num_episodes=0

    def add_episode(self,obs_list,action_list,reward_list,done_list=None,
                    action_mask=None,continuation_list=None):
        if self.num_episodes>=self.max_episodes:
            raise RuntimeError(
                f"Replay buffer is full ({self.max_episodes} episodes)."
            )

        idx=self.num_episodes
        T=len(action_list)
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

        if action_mask is None:
            # Backwards-compatible path for non-Atari callers. Atari
            # collection always passes the environment-provided mask.
            action_mask = np.ones(self.action_dim,dtype=np.bool_)
        action_mask=np.asarray(action_mask,dtype=np.bool_)
        if action_mask.shape != (self.action_dim,):
            raise ValueError(
                f"Expected action mask shape ({self.action_dim},), "
                f"got {action_mask.shape}."
            )
        if not action_mask.any():
            raise ValueError("An episode action mask must allow an action.")

        actions=np.asarray(action_list,dtype=np.int64)
        if np.any(actions < 0) or np.any(actions >= self.action_dim):
            raise ValueError("Episode contains an out-of-range action index.")
        if np.any(~action_mask[actions]):
            raise ValueError("Episode contains an action invalid for its mask.")

        if continuation_list is not None:
            if len(continuation_list) != T:
                raise ValueError(
                    "Actions and continuation values must have the same length."
                )
            continuation=np.asarray(continuation_list,dtype=np.float32)
            if np.any((continuation < 0.0) | (continuation > 1.0)):
                raise ValueError("Continuation values must be in [0, 1].")
        elif done_list is None:
            self.continue_pred[idx,:T]=1.0
        else:
            if len(done_list) != T:
                raise ValueError("Actions and done values must have the same length.")
            self.continue_pred[idx,:T]=1.0-np.array(done_list,dtype=np.float32)

        self.action_masks[idx]=action_mask

        self.observations[idx,:T+1]=np.array(obs_list,dtype=np.uint8)
        self.actions[idx,:T]=actions
        self.rewards[idx,:T]=np.array(reward_list,dtype=np.float32)
        if continuation_list is not None:
            self.continue_pred[idx,:T]=continuation
        self.episode_lengths[idx]=T
        self.num_episodes+=1

    def sample_sequence(self,batch_size=50,seq_len=50):
        obs_batch=np.zeros(
            (batch_size,seq_len+1,*self.obs_shape),dtype=np.uint8
        )
        action_batch=np.zeros(
            (batch_size,seq_len),dtype=np.int64
        )
        reward_batch=np.zeros(
            (batch_size,seq_len),dtype=np.float32
        )
        continue_batch=np.zeros(
            (batch_size,seq_len),dtype=np.float32
        )
        mask_batch=np.zeros(
            (batch_size,self.action_dim),dtype=np.bool_
        )

        if self.num_episodes == 0:
            raise ValueError("Cannot sample from an empty replay buffer.")
        if seq_len <= 0:
            raise ValueError("seq_len must be positive.")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        valid_episodes=np.flatnonzero(self.episode_lengths[:self.num_episodes] >= seq_len)
        if len(valid_episodes) == 0:
            raise ValueError(
                f"No stored episode is long enough for seq_len={seq_len}."
            )

        for idx in range(batch_size):
            ep_idx=int(np.random.choice(valid_episodes))

            max_start=self.episode_lengths[ep_idx]-seq_len
            start_indices=np.random.randint(0,max_start+1)
            end=start_indices+seq_len

            obs_batch[idx]=self.observations[ep_idx,start_indices:end+1]
            action_batch[idx]=self.actions[ep_idx,start_indices:end]
            reward_batch[idx]=self.rewards[ep_idx,start_indices:end]
            continue_batch[idx]=self.continue_pred[ep_idx,start_indices:end]
            mask_batch[idx]=self.action_masks[ep_idx]

        return obs_batch,action_batch,reward_batch,continue_batch,mask_batch


    def save(self,path):
        np.savez(path,
            observations=self.observations[:self.num_episodes],
            actions=self.actions[:self.num_episodes],
            rewards=self.rewards[:self.num_episodes],
            action_masks=self.action_masks[:self.num_episodes],
            num_episodes=self.num_episodes,
            episode_lengths=self.episode_lengths[:self.num_episodes],
            continue_=self.continue_pred[:self.num_episodes],
        )
        print(f"Saved {self.num_episodes} episodes to {path}")

    def load(self,path):
        data=np.load(path)
        self.num_episodes=int(data["num_episodes"])
        self.episode_lengths[:self.num_episodes]=data["episode_lengths"]
        self.observations[:self.num_episodes]=data["observations"]
        self.actions[:self.num_episodes]=data["actions"]
        self.rewards[:self.num_episodes]=data["rewards"]
        if "action_masks" not in data:
            raise ValueError(
                "Replay file does not contain episode action masks; "
                "it cannot be loaded safely for masked training."
            )
        loaded_masks=np.asarray(data["action_masks"],dtype=np.bool_)
        if loaded_masks.shape != (self.num_episodes,self.action_dim):
            raise ValueError(
                f"Expected saved masks shaped ({self.num_episodes}, "
                f"{self.action_dim}), got {loaded_masks.shape}."
            )
        self.action_masks[:self.num_episodes]=loaded_masks
        if "continue_" in data:
            self.continue_pred[:self.num_episodes]=data["continue_"]
        else:
            for i in range(self.num_episodes):
                self.continue_pred[i,:self.episode_lengths[i]]=1.0
        print(f"Loaded {self.num_episodes} episodes from {path}")

    def __len__(self):
        return self.num_episodes
