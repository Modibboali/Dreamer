import torch
from dataclasses import dataclass

@dataclass
class Config:
    img_size:int=64
    img_channels:int=3
    action_dim:int=18
    out_channels:int=384
    hidden_head:int=400
    ac_hidden_dim:int=400
    horizon:int=15
    lam:float=0.95
    gamma:float=0.99
    #rssm
    hidden_dim:int=600
    groups:int=32
    classes:int=32
    s_dim:int=1024
    embed_dim:int=6144
    imagine_horizon:int=15
    entropy_coef:float=3e-4
    tau:float=0.98
    seq_len:int=50
    batch_size:int=16
    #new
    free_bits:float=1.0
    unimix:float=0.01
    beta_pred:float=1.0
    beta_dyn:float=0.5
    beta_rep:float=0.1
    num_bins:int=255
    v_min:int=-20
    v_max:int=20
    perc_low:int=5
    perc_high:int=95
    max_episodes:int=200
    max_steps:int=500
    wm_lr:int=1e-4
    a_lr:int=3e-4
    c_lr:float=3e-4
    grad_clip:float=100.0
    #train
    total_steps:int=100
    warmup_episodes:int=6
    collect_every:int=10
    log_every:int=100
    save_every:int=500
    # environment scheduling
    env_mode:str="atari"
    atari_games:tuple=(
        "breakout",
        "pong",
        "space_invaders",
        "qbert",
        "seaquest",
        "ms_pacman",
    )
    seed:int=0


    def __post_init__(self):
        self.latent_dim=self.hidden_dim+self.s_dim
        self.device=select_device()

        assert self.s_dim==self.groups*self.classes, \
            f"s_dim ({self.s_dim}) must equal groups*classes ({self.groups * self.classes})"

        self.validate()

    def validate(self, games=None):
        if self.action_dim != 18:
            raise ValueError(f"action_dim must be 18, got {self.action_dim}.")
        if self.env_mode not in ("atari", "crafter"):
            raise ValueError(f"Unknown env_mode '{self.env_mode}'.")
        if self.env_mode == "atari" and not self.atari_games and games is None:
            raise ValueError("At least one Atari game must be configured.")
        if games is not None and not games:
            raise ValueError("At least one training game must be configured.")
        for name, value in (
            ("max_episodes", self.max_episodes),
            ("max_steps", self.max_steps),
            ("seq_len", self.seq_len),
            ("batch_size", self.batch_size),
            ("horizon", self.horizon),
            ("imagine_horizon", self.imagine_horizon),
            ("collect_every", self.collect_every),
            ("log_every", self.log_every),
            ("save_every", self.save_every),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}.")
        if self.seq_len > self.max_steps:
            raise ValueError("seq_len cannot exceed max_steps.")
        if self.total_steps < 0 or self.warmup_episodes < 0:
            raise ValueError("total_steps and warmup_episodes cannot be negative.")
        for name, value in (("wm_lr", self.wm_lr), ("a_lr", self.a_lr), ("c_lr", self.c_lr)):
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}.")


def select_device():
    """Select the fastest supported torch device in priority order."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
