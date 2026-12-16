# Dreamer v3

A complete, from-scratch implementation of **DreamerV3** (Hafner et al., 2023) in PyTorch, built component-by-component with a verification gate on every file. No RL libraries — the GRU, RSSM, categorical latents, twohot/symlog machinery, imagination rollout, and actor-critic losses are all hand-written and individually tested.

This is the fourth stop in a self-directed World Models curriculum, each model built from the ground up to understand *how you compress the world for planning*:

- **Ha & Schmidhuber** → [World_Model](https://github.com/tesla-agi/World_Model)
- **DreamerV1** → [Dreamer-v1](https://github.com/tesla-agi/Dreamer-v1)
- **DreamerV2** → [Dreamer-v2](https://github.com/tesla-agi/Dreamer-v2)
- **DreamerV3** → this repo

![dream](dream.gif)

*Left: real Crafter frames. Right: the world model's reconstruction, then its imagined ("dreamed") rollout once real observations are cut off. Where the right side drifts from the left is where imagination breaks down.*

---

## Table of contents

- [What this is](#what-this-is)
- [The curriculum: V1 → V2 → V3](#the-curriculum-v1--v2--v3)
- [The core idea in one paragraph](#the-core-idea)
- [Architecture](#architecture)
- [The V3-specific mechanisms (and why each exists)](#the-v3-specific-mechanisms-and-why-each-exists)
- [File-by-file guide](#file-by-file-guide)
- [The training loop](#the-training-loop)
- [Results](#results)
- [How to run](#how-to-run)
- [What I learned building this](#what-i-learned-building-this)
- [References](#references)

---

## What this is

DreamerV3 is a **model-based reinforcement learning** agent. Instead of learning a policy directly from environment interaction (expensive and slow), it:

1. Learns a **world model** — a compressed, predictive model of the environment from pixels.
2. Trains a **policy entirely inside that world model's imagination** — dreaming trajectories at zero real-environment cost.
3. Collects a little real experience with the improving policy, which sharpens the world model, which improves the policy — a co-evolving loop.

Built and tested on **Crafter** (`CrafterReward-v1`), a 2D survival game with sparse, achievement-based reward — chosen as a correctness gate because it stresses categorical latents and reward modeling. Everything runs on a single machine (M-series Mac, MPS backend).

---

## The curriculum: V1 → V2 → V3

Every version answers the same question — *how do you compress the world for planning?* — differently. Building all three from scratch makes the deltas concrete.

| | **Ha & Schmidhuber** | **DreamerV1** | **DreamerV2** | **DreamerV3** |
|---|---|---|---|---|
| Latent | VAE (Gaussian z) | RSSM, Gaussian stochastic | RSSM, categorical (32×32) | RSSM, categorical + unimix |
| Dynamics | MDN-RNN | GRU (RSSM) | GRU (RSSM) | GRU (RSSM) |
| Policy learning | CMA-ES (evolution) | actor-critic, analytic grads | REINFORCE + entropy | REINFORCE + entropy |
| KL handling | — | plain KL | KL balancing (α) | free bits + β-weighted dyn/rep |
| Reward/value | scalar MSE | scalar MSE | scalar MSE | **symlog + twohot** (distributional) |
| Value scaling | — | — | — | **percentile return normalization** |
| Env | CarRacing | Pendulum | Crafter | Crafter |

**DreamerV1** ([repo](https://github.com/tesla-agi/Dreamer-v1)) — <!-- FILL IN: e.g. "solved Pendulum; full RSSM (both paths), sequential ELBO, actor-critic in imagination with λ-returns." -->

**DreamerV2** ([repo](https://github.com/tesla-agi/Dreamer-v2)) — <!-- FILL IN: e.g. "targeted Crafter; categorical latents with straight-through estimator, KL balancing (α=0.8), REINFORCE actor + target critic. Result: ___" -->

**DreamerV3** (this repo) — robustness patches on V2's skeleton so one config works across domains: symlog, twohot, free bits, unimix, percentile return normalization, distributional critic with EMA slow-target. The RSSM, categorical latents, and actor-critic-in-imagination all survive from V2.

---

## The core idea

Act in the real world a little → learn a better model of it → practice entirely inside your head → return a better agent → repeat. The world model is a **simulator you build from your own experience**, and the policy is a student who trains almost entirely in that simulator. The two co-evolve: a better policy visits more interesting states, which gives the world model better data, which makes the imagination more accurate, which makes the policy better. (Cricket analogy: play a real match, go home and drill exactly the situations you faced, play again slightly better tomorrow — rather than watching others for ten days and only then practicing.)

---

## Architecture


![architecture](architecture.svg)

The **latent** the actor and critic consume is `[h, s]` — the deterministic GRU state concatenated with the stochastic categorical state, dimension `600 + 1024 = 1624`. The policy never sees pixels, only this compressed latent, which is exactly why it can train entirely inside imagination: a dreamed latent and a real latent look identical to the actor.



---

## The V3-specific mechanisms (and why each exists)

These are the changes that separate V3 from V2. Each solves a specific problem, and together they're what let one hyperparameter config work across wildly different domains.

**symlog / symexp** — `symlog(x) = sign(x)·log(1+|x|)`. Compresses extreme magnitudes so the network sees a tame range regardless of whether rewards are ±1 or ±10,000. `symexp` is the inverse, used only when *reading a value back out* — never inside a loss.

**twohot encoding** — rather than regressing a scalar reward/value with MSE (which forces a single mean onto multimodal return distributions), the reward and value heads output a **distribution over 255 bins**, and the target is encoded as a soft two-hot vector. The loss becomes a cross-entropy between distributions. This is why the reward and critic losses start at `log(255) ≈ 5.54` (max-entropy baseline) and fall as they concentrate.

**categorical latents + unimix** — the stochastic state is 32 groups × 32 classes of discrete categoricals (not a Gaussian). **Unimix** blends `0.99·softmax + 0.01·uniform` per group before sampling, flooring every class probability off zero so no class goes permanently dead and the KL can't blow to infinity.

**free bits** — the KL term is clamped at a floor of **1 nat per group** *before* summing over the 32 groups (`max(1, KL)` per group). Below the floor, the KL gradient is switched off, preventing posterior collapse — the model doesn't waste capacity driving already-small KLs to zero. At init this shows as `kl_dyn = kl_rep = 32.0` (32 groups × 1 nat floor).

**KL balancing → dyn/rep split** — the KL is split into two stop-gradient directions with fixed β weights: dynamics loss `β_dyn·KL(sg(post) ‖ prior)` (prior chases the posterior, β=0.5) and representation loss `β_rep·KL(post ‖ sg(prior))` (posterior yields gently, β=0.1).

**distributional critic + EMA slow target** — the critic predicts a twohot distribution over value bins, not a scalar. A slow copy of the critic, updated by exponential moving average (`τ=0.98`), provides the bootstrap target — anchoring the critic against self-referential drift, since the return target is computed from the critic's own estimates.

**percentile return normalization (S)** — advantages are divided by the 5th–95th percentile spread of returns (floored at 1). This rescales wildly different reward magnitudes to a common range so a single actor learning rate works everywhere. S lives in the **actor** loss (scaling advantages); it is distinct from the slow critic, which lives in the **critic** loss (anchoring drift).

---

## File-by-file guide

Built bottom-up, each file verified before the next depended on it.

| File | What it does |
|---|---|
| `utils/symlog.py` | `symlog`/`symexp` + `TwoHot` class (encode target → bins, decode bins → scalar) |
| `utils/distributions.py` | `unimix` (per-group prob floor) + `sample_ste` (straight-through categorical sample) |
| `replay_buffer.py` | pre-allocated numpy buffer; stores uint8 obs, int actions, continue flags; samples contiguous `seq_len+1` sequences |
| `config.py` | single dataclass of all hyperparameters; derives `latent_dim`, asserts `s_dim == groups·classes` |
| `encoder.py` | conv stack, image `(64,64,3)` → embedding `6144` |
| `decoder.py` | deconv stack, latent `1624` → image `(3,64,64)` |
| `GRU.py` | hand-built GRU cell (update/reset/candidate gates from scratch) |
| `rssm.py` | recurrent state-space model; `obs_step` (posterior) and `imagine_step` (prior), both computing distributions off the same `h_t` for KL consistency |
| `heads.py` | reward head (255 twohot logits) + continue head (binary logit) |
| `world_model.py` | wraps encoder+RSSM+decoder+heads; `observe` (roll over a real sequence) + `compute_loss` (recon + reward + continue + free-bits KL) |
| `actor.py` | `(h,s)` → `OneHotCategorical` over actions |
| `critic.py` | `(h,s)` → 255 twohot value logits; `update_target` EMA helper |
| `imagine.py` | `imagine_rollout` (H-step prior unroll), `lambda_returns`, `compute_S` |
| `losses.py` | actor loss (REINFORCE + normalized advantage + entropy) and critic loss (twohot CE + slow-critic bootstrap) |
| `train.py` | the interleaved training loop: collect → train WM → imagine + train AC → repeat |
| `watch.py` | load checkpoints, roll the agent, decode real vs. dreamed frames into a GIF |

---

## The training loop

DreamerV3 interleaves world-model and policy training **every iteration** (not two separate phases), which is what enables the co-evolution. Three separate optimizers keep the phases clean — the world model is "frozen" during policy training not by `requires_grad=False`, but by (a) detaching the imagination rollout so no gradient reaches WM params, and (b) simply not stepping the WM optimizer during the actor-critic phase.
warmup: collect a few episodes with the untrained actor

each step:
(periodically) collect one real episode with the current actor
── world-model phase ──
sample a batch → compute_loss → wm_opt.step()
── actor-critic phase ──
observe → posterior seeds (detached)
imagine H steps from every seed
actor loss + critic loss → a_opt.step(), c_opt.step()
update_target(critic, target_critic, τ) # EMA
The gradient boundary is the subtle part: seeds are detached, the sampled action fed forward is detached (REINFORCE learns from `log_prob × advantage`, not by backprop through dynamics), and reward/continue are detached (they're targets). Only the actor's `log_prob` and the critic's own forward pass carry gradient.

---

## Results

Trained on Crafter on an M-series Mac (MPS), <!-- FILL IN: e.g. "5,000 gradient steps, ~3.5 hours" -->.

- **World-model loss** dropped from ~25.6 → ~19.5, then plateaued as the prediction terms fit and the KL terms settled at the free-bits floor.
- **Critic loss** collapsed from the distributional baseline (`log 255 ≈ 5.54`) to ~0.7 — the value function learning to predict returns confidently.
- **Actor loss** oscillated near zero, as expected for a balanced REINFORCE advantage signal.
- **Episode return** <!-- FILL IN your first-fifth vs last-fifth numbers; be honest -->.
- The **dream GIF** shows the world model reconstructing real frames accurately and its imagined rollouts drifting the further they extend — visual confirmation the model learned frame prediction.

**Honest scope note:** the *implementation* is complete and the training loop is stable end-to-end; every V3 mechanism behaves as designed. Full Crafter *performance* requires the paper's ~1M-environment-step budget, which is far beyond single-laptop scale. This repo demonstrates a correct, stable DreamerV3 that learns its world model and value function — not a run trained to published scores.

---

## How to run

```bash
# dependencies (pinned versions matter — see note below)
pip install torch numpy gym==0.23.1 crafter imageio tqdm

# train
python train.py

# visualize dreams from the saved checkpoint
python watch.py
```

Version pins that matter:
- `gym==0.23.1` — later gym (0.26+) changed the reset/step API to tuples and breaks Crafter's 4-tuple `step` interface.
- `numpy` 1.26.x — numpy 2.x removed `np.bool8`, which gym 0.23.1 depends on.

Checkpoints are saved to `checkpoint/` (gitignored). `train.py` runs the full collect→train loop; `watch.py` loads `wm.pth` + `actor.pth` and writes `dream.gif`.

---

## What I learned building this

- **V3 is robustness patches on V2's skeleton**, not a rewrite. The RSSM, categorical latents, KL balancing, and actor-critic-in-imagination all survive; V3 adds the scale-invariance layer (symlog, twohot, free bits, return norm) on top.
- **Scale invariance is V3's unifying theme.** symlog compresses ranges; twohot avoids MSE collapsing multimodal returns to a single mean; return normalization keeps advantages in a common range. Together they're why one config works across domains.
- **The gradient boundary is the crux of imagination.** Getting the detaches exactly right — seed, action, reward, continue — is what keeps the frozen world model from being corrupted by policy gradients while still letting the actor learn via REINFORCE.
- **Two mechanisms people conflate are actually distinct:** percentile return-norm S (actor loss, scales advantages) vs. the EMA slow critic (critic loss, anchors drift). Different losses, different problems.
- **Interleaved training buys sample efficiency at the cost of stability** — the policy trains against a moving world model, and much of V3's machinery (free bits, slow critic, return norm) exists specifically to keep that moving-target loop from oscillating.

---

## References

- **DreamerV3** — Hafner, Pasukonis, Ba, Lillicrap (2023), *Mastering Diverse Domains through World Models* — [arxiv.org/abs/2301.04104](https://arxiv.org/abs/2301.04104)
- **DreamerV2** — Hafner, Lillicrap, Norouzi, Ba (2020), *Mastering Atari with Discrete World Models* — [arxiv.org/abs/2010.02193](https://arxiv.org/abs/2010.02193)
- **DreamerV1** — Hafner, Lillicrap, Ba, Norouzi (2019), *Dream to Control: Learning Behaviors by Latent Imagination* — [arxiv.org/abs/1912.01603](https://arxiv.org/abs/1912.01603)
- **World Models** — Ha, Schmidhuber (2018), *Recurrent World Models Facilitate Policy Evolution* — [arxiv.org/abs/1803.10122](https://arxiv.org/abs/1803.10122) · interactive version: [worldmodels.github.io](https://worldmodels.github.io)
- **Crafter** — Hafner (2021), *Benchmarking the Spectrum of Agent Capabilities* — [arxiv.org/abs/2109.06780](https://arxiv.org/abs/2109.06780)
- **PlaNet** (the original RSSM) — Hafner et al. (2018), *Learning Latent Dynamics for Planning from Pixels* — [arxiv.org/abs/1811.04551](https://arxiv.org/abs/1811.04551)
- **twohot / symlog value learning** — the distributional regression trick DreamerV3 uses; discussed in the DreamerV3 paper (§ symlog predictions) and originating in categorical/HL-Gauss value learning (Bellemare et al. 2017, *A Distributional Perspective on RL* — [arxiv.org/abs/1707.06887](https://arxiv.org/abs/1707.06887))
