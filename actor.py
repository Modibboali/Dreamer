
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import OneHotCategorical

class Actor(nn.Module):
    def __init__(
        self,
        latent_dim=1624,
        action_dim=18,
        hidden_dim=400,
    ):
        super().__init__()

        self.action_dim = action_dim

        self.fc1 = nn.Linear(latent_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)

    def _masked_logits(self, h, s, action_mask):
        """
        Args:
            h:           Deterministic state, shape (B, hidden_dim).
            s:           Stochastic state, shape (B, stochastic_dim).
            action_mask: Boolean mask, shape (B, action_dim),
                         or a shared mask of shape (action_dim,).

        Returns:
            Masked action logits.
        """

        if h.shape[:-1] != s.shape[:-1]:
            raise ValueError(
                f"h and s must have matching batch dimensions: "
                f"{h.shape} vs {s.shape}"
            )

        latent = torch.cat([h, s], dim=-1)

        x = F.relu(self.fc1(latent))
        x = F.relu(self.fc2(x))
        logits = self.fc3(x)

        if action_mask is None:
            raise ValueError("action_mask must be provided.")

        mask = torch.as_tensor(
            action_mask,
            dtype=torch.bool,
            device=logits.device,
        )


        if mask.shape[-1] != self.action_dim:
            raise ValueError(
                f"Last mask dimension must be {self.action_dim}, "
                f"got {mask.shape[-1]}."
            )

        if mask.ndim == 1:
            mask = mask.reshape(
                *((1,) * (logits.ndim - 1)),
                self.action_dim,
            )
        elif mask.ndim < logits.ndim:
            if mask.shape[:-1] != logits.shape[:mask.ndim - 1]:
                raise ValueError(
                    f"Mask batch dimensions {mask.shape[:-1]} "
                    f"do not match logits {logits.shape}."
                )

            # Insert singleton time dimensions.
            mask = mask.reshape(
                *mask.shape[:-1],
                *((1,) * (logits.ndim - mask.ndim)),
                self.action_dim,
            )

        try:
            mask = torch.broadcast_to(mask, logits.shape)
        except RuntimeError as exc:
            raise ValueError(
                f"Mask shape {tuple(mask.shape)} cannot broadcast "
                f"to logits shape {tuple(logits.shape)}."
            ) from exc

        if not torch.all(mask.any(dim=-1)):
            raise ValueError(
                "Every batch element must have at least one valid action."
            )
        # Invalid actions receive zero probability.
        return logits.masked_fill(~mask, float("-inf"))

    def forward(self, h, s, action_mask):
        return OneHotCategorical(logits=self._masked_logits(h, s, action_mask))
