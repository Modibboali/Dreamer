import numpy as np

from replay_buffer import ReplayBuffer


def _episode(episode_id, action_dim=18):
    mask = np.zeros(action_dim, dtype=np.bool_)
    action = episode_id % action_dim
    mask[action] = True
    obs = [
        np.full((2, 2, 3), episode_id, dtype=np.uint8),
        np.full((2, 2, 3), episode_id + 1, dtype=np.uint8),
        np.full((2, 2, 3), episode_id + 2, dtype=np.uint8),
    ]
    return obs, [action, action], [float(episode_id), float(episode_id)], mask


def test_circular_replacement_preserves_masks_and_actions(tmp_path):
    buffer = ReplayBuffer(obs_shape=(2, 2, 3), max_episodes=3, max_steps=2)

    for episode_id in range(5):
        obs, actions, rewards, mask = _episode(episode_id)
        buffer.add_episode(obs, actions, rewards, action_mask=mask)

    assert len(buffer) == 3
    assert buffer.insert_index == 2
    assert int(buffer.occupied.sum()) == 3

    np.random.seed(7)
    observations, actions, rewards, continues, masks = buffer.sample_sequence(
        batch_size=100, seq_len=2
    )
    valid_pairs = {(2, 2), (3, 3), (4, 4)}
    for obs, action_row, reward_row, mask in zip(
        observations, actions, rewards, masks
    ):
        action = int(action_row[0])
        assert mask[action]
        assert (action, int(obs[0, 0, 0, 0])) in valid_pairs
        assert reward_row[0] in (2.0, 3.0, 4.0)

    path = tmp_path / "replay.npz"
    buffer.save(path)
    restored = ReplayBuffer(obs_shape=(2, 2, 3), max_episodes=3, max_steps=2)
    restored.load(path)
    assert restored.num_episodes == buffer.num_episodes
    assert restored.insert_index == buffer.insert_index
    assert np.array_equal(restored.occupied, buffer.occupied)
    assert np.array_equal(restored.action_masks, buffer.action_masks)
    assert np.array_equal(restored.actions, buffer.actions)


def test_replay_rejects_capacity_mismatch(tmp_path):
    source = ReplayBuffer(obs_shape=(2, 2, 3), max_episodes=2, max_steps=2)
    obs, actions, rewards, mask = _episode(0)
    source.add_episode(obs, actions, rewards, action_mask=mask)
    path = tmp_path / "replay.npz"
    source.save(path)

    target = ReplayBuffer(obs_shape=(2, 2, 3), max_episodes=3, max_steps=2)
    try:
        target.load(path)
    except ValueError as exc:
        assert "capacity mismatch" in str(exc)
    else:
        raise AssertionError("Capacity mismatch was accepted.")
