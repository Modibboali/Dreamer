
import numpy as np
import torch


@torch.no_grad()
def select_env_action(
    actor,
    h,
    s,
    action_mask,
    device,
    deterministic=False,
):
    """
    Select an action for one environment.

    Returns:
        action: Integer ALE action index.
    """

    h = h.to(device)
    s = s.to(device)

    if h.ndim == 1:
        h = h.unsqueeze(0)

    if s.ndim == 1:
        s = s.unsqueeze(0)

    mask = torch.as_tensor(
        action_mask,
        dtype=torch.bool,
        device=device,
    ).unsqueeze(0)

    dist = actor(h, s, mask)

    if deterministic:
        action = dist.probs.argmax(dim=-1)
    else:
        action = dist.sample().argmax(dim=-1)

    return int(action.item())


def select_random_action(action_mask):
    """Sample uniformly from the game's valid actions."""
    valid_actions = np.flatnonzero(action_mask)

    if len(valid_actions) == 0:
        raise ValueError("No valid actions available.")

    return int(np.random.choice(valid_actions))
