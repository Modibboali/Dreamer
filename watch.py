import torch
import torch.nn.functional as F
import numpy as np
import os
import gym
import crafter
import imageio

from world_model import WorldModel
from actor import Actor
from config import *

cfg=Config()


def load_agent():
    wm=WorldModel(hidden_dim=cfg.hidden_dim,a_dim=cfg.action_dim,
                    groups=cfg.groups,classes=cfg.classes,
                    hidden_head=cfg.hidden_head).to(cfg.device)
    actor=Actor(latent_dim=cfg.latent_dim,action_dim=cfg.action_dim,
                  hidden_dim=cfg.ac_hidden_dim).to(cfg.device)

    wm.load_state_dict(torch.load("checkpoint/wm.pth",map_location=cfg.device))
    actor.load_state_dict(torch.load("checkpoint/actor.pth",map_location=cfg.device))
    wm.eval()
    actor.eval()
    return wm,actor


@torch.no_grad()
def watch_dream(wm,actor,context_steps=25,dream_steps=25,out_path="dream.gif"):
    """
    Roll the real env for `context_steps` (posterior, grounded in real frames),
    then cut the observations off and let the world model DREAM forward
    `dream_steps` using imagine_step (prior only). Decode both and stack
    real | dreamed side by side.
    """
    env=gym.make("CrafterReward-v1")
    obs=env.reset()
    action_mask=np.zeros(cfg.action_dim,dtype=np.bool_)
    action_mask[:env.action_space.n]=True
    action_mask=torch.from_numpy(action_mask).to(cfg.device)

    h,s=wm.rssm.init_state(1,cfg.device)
    a_prev=torch.zeros(1,cfg.action_dim,device=cfg.device)

    real_frames=[]
    recon_frames=[]

    # ---- CONTEXT PHASE: real observations, posterior path ----
    for _ in range(context_steps):
        obs_t=torch.from_numpy(obs).unsqueeze(0).to(cfg.device)
        embed=wm.encoder(obs_t)
        h,s,_,_=wm.rssm.obs_step(h,s,a_prev,embed)

        # decode the model's reconstruction of the current state
        latent=torch.cat([h, s],dim=-1)
        recon=wm.decoder(latent)                      # (1,3,64,64) in [0,1]

        real_frames.append(obs.astype(np.uint8))
        recon_frames.append(to_frame(recon))

        dist=actor(h,s,action_mask)
        action_onehot=dist.sample()
        a_prev=action_onehot
        a_t=action_onehot.argmax(-1).item()

        obs,reward,done,info=env.step(a_t)
        if done:
            obs=env.reset()
            h, s=wm.rssm.init_state(1,cfg.device)
            a_prev=torch.zeros(1,cfg.action_dim,device=cfg.device)

    # ---- DREAM PHASE: no more real observations, prior path only ----
    # keep stepping the REAL env in parallel just to have something to compare against
    for _ in range(dream_steps):
        # the model dreams: imagine_step advances state with NO observation
        dist=actor(h, s, action_mask)
        action_onehot=dist.sample()
        a_t=action_onehot.argmax(-1).item()
        h,s,_=wm.rssm.imagine_step(h,s,action_onehot)

        latent=torch.cat([h, s],dim=-1)
        dreamed=wm.decoder(latent)

        # real env steps with the same action, for side-by-side truth
        obs,reward,done,info=env.step(a_t)

        real_frames.append(obs.astype(np.uint8))
        recon_frames.append(to_frame(dreamed))
        if done:
            break

    env.close()

    # stack real | model  side by side, write a gif
    combined=[]
    for real,model in zip(real_frames,recon_frames):
        pair=np.concatenate([real,model], axis=1)   # (64, 128, 3)
        combined.append(pair)

    imageio.mimsave(out_path,combined,fps=8)
    print(f"saved {out_path}  (left = real Crafter, right = world model)")
    print(f"context steps: {context_steps} (grounded), dream steps: {dream_steps} (imagined)")


def to_frame(x):
    """(1,3,64,64) float [0,1]  ->  (64,64,3) uint8"""
    x=x.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy()
    return (x * 255).astype(np.uint8)


if __name__ == "__main__":
    wm,actor=load_agent()
    watch_dream(wm,actor,context_steps=25,dream_steps=25)
