# Super Mario Bros PPO

Deep reinforcement learning agent trained to play **Super Mario Bros (NES) — World 1-1** using **Proximal Policy Optimization (PPO)**, a convolutional policy, custom reward shaping, visual preprocessing, temporal frame stacking, vectorized environments, checkpoint selection, and deterministic evaluation.

<p align="center">
  <img src="media/video-1-1.gif" alt="PPO agent playing Super Mario Bros World 1-1" width="560">
</p>

## Overview

This project implements a complete visual reinforcement learning pipeline around `gym-super-mario-bros` and Stable-Baselines3.

Rather than training directly from the raw emulator output, the environment is engineered to provide a more compact and informative learning problem:

- RGB frames are converted to grayscale.
- Observations are resized to **84 × 84** and normalized to **[0, 1]**.
- Four consecutive processed frames are stacked to provide short-term temporal information.
- Actions are repeated through a frame-skip mechanism.
- The default environment reward is augmented with progress-, event-, and completion-based signals.
- PPO collects experience in parallel from **16 environments**.
- Observation and reward statistics are normalized with `VecNormalize`.
- Intermediate checkpoints are evaluated deterministically and the best policy is retained independently of the final training iteration.

The complete experiment, design rationale, training logs, evaluation process, and discussion are documented in [`super-mario-bros-ppo.ipynb`](./super-mario-bros-ppo.ipynb).

---

## Key Results

### Action-space baseline

Before PPO training, two action configurations were compared over **500 random-policy episodes each**.

| Action space | Mean x-distance | Mean reward |
|---|---:|---:|
| `RIGHT_ONLY` | 704.93 | 832.12 |
| `CUSTOM_MOVE` | **792.66** | **974.06** |

The custom action space extends `RIGHT_ONLY` with an isolated jump action, improving both mean distance and reward under random exploration.

### PPO training

The PPO agent was trained for **1,000,000 global timesteps**.

The best deterministic evaluation was obtained at:

- **900,000 global timesteps**
- **Mean reward: 4,876.60**

The final policy at 1,000,000 timesteps did not outperform the earlier checkpoint, demonstrating why periodic evaluation and checkpoint selection are important in deep reinforcement learning.

> **Checkpoint naming note**
> The retained model is stored as `ppo_56250.zip`. The checkpoint index is based on callback calls rather than global environment timesteps. With 16 vectorized environments:
>
> `56,250 × 16 = 900,000 global timesteps`

---

## Reinforcement Learning Pipeline

```text
Super Mario Bros NES environment
        │
        ▼
JoypadSpace
        │
        ▼
CustomReward
        │
        ▼
PreprocessFrame
RGB → grayscale → 84×84 → [0,1]
        │
        ▼
CustomStackFrames
4-frame stack + 4-step frame skip
        │
        ▼
SubprocVecEnv × 16
        │
        ▼
VecMonitor
        │
        ▼
VecNormalize
        │
        ▼
PPO + CnnPolicy
```

---

## Environment Design

### Action space

The control space starts from `RIGHT_ONLY` and adds a standalone `"A"` action.

This preserves a compact discrete action space while allowing the agent to jump without necessarily combining the jump with rightward movement.

### Visual preprocessing

Each emulator frame is:

1. converted from RGB to grayscale;
2. resized from the original NES observation to **84 × 84**;
3. cast to `float32`;
4. normalized to **[0, 1]**.

This reduces the dimensionality of the state representation while preserving the geometry required for navigation and obstacle interaction.

### Temporal information

A single image does not indicate motion direction. To provide short-term temporal context without using a recurrent policy, the environment returns a stack of the **four most recent processed frames**.

The selected action is also repeated for **four emulator steps**, with rewards accumulated across those steps.

Final observation shape:

```text
(4, 84, 84)
```

---

## Reward Shaping

The custom reward wrapper supplements the environment reward with additional task-oriented signals:

| Event | Additional reward |
|---|---:|
| Coin collected | +5 |
| Enemy defeated | +10 |
| Level flag reached | +500 |
| Every 300 px of progress | +100 |
| Positive horizontal movement | +0.1 per x pixel |
| Prolonged lack of forward progress | -1 |

The reward logic uses changes in game state between consecutive steps, preventing cumulative statistics from being repeatedly rewarded.

A lightweight stagnation detector also discourages the agent from remaining trapped without horizontal progress.

---

## PPO Configuration

The final training configuration uses Stable-Baselines3 PPO with a convolutional policy.

| Parameter | Value |
|---|---:|
| Policy | `CnnPolicy` |
| Initial learning rate | `3e-4` |
| Learning-rate schedule | Linear decay |
| `n_steps` | 256 |
| Batch size | 256 |
| `gamma` | 0.995 |
| `gae_lambda` | 0.95 |
| PPO clip range | 0.10 |
| Entropy coefficient | 0.01 |
| Maximum gradient norm | 0.5 |
| Target KL divergence | 0.03 |
| Parallel environments | 16 |
| Total training budget | 1,000,000 timesteps |

Since observations are already normalized to `[0, 1]`, image normalization inside the SB3 policy is disabled.

---

## Training Infrastructure

Training uses:

- `SubprocVecEnv` for parallel data collection;
- `VecMonitor` for episode statistics;
- `VecNormalize` for observation and reward normalization;
- TensorBoard-compatible logging;
- periodic model checkpoints;
- deterministic evaluation every 50,000 global timesteps;
- persistence of the matching `VecNormalize` state for each saved model.

The trained PPO policy and its normalization state must be loaded together for correct evaluation.

---

## Repository Structure

```text
super-mario-bros-ppo/
├── README.md
├── requirements.txt
├── super-mario-bros-ppo.ipynb
├── mario_ppo_checkpoints/
│   ├── best_model.txt
│   ├── ppo_56250.zip
│   └── ppo_56250_vecnormalize.pkl
└── media/
    ├── Mario_W1_L1.mp4
    └── video-1-1.gif
```

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/pablonietopareja/super-mario-bros-ppo.git
cd super-mario-bros-ppo
```

### 2. Create a Python environment

The project was developed with **Python 3.8**.

Using Conda:

```bash
conda create -n mario-ppo python=3.8
conda activate mario-ppo
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Open the notebook

```bash
jupyter notebook super-mario-bros-ppo.ipynb
```

The notebook contains the complete implementation and the stored outputs from the original training experiment.

---

## Loading the Best Checkpoint

The repository includes the selected PPO checkpoint and its corresponding normalization state:

```text
mario_ppo_checkpoints/ppo_56250.zip
mario_ppo_checkpoints/ppo_56250_vecnormalize.pkl
```

The notebook contains the complete loading and evaluation procedure using `PPO.load()` and `VecNormalize.load()`.

---

## Media

A recorded run of the trained agent is available in:

```text
media/Mario_W1_L1.mp4
```

The animated preview used in this README is:

```text
media/video-1-1.gif
```

---

## Limitations

The experiment intentionally focuses on a single controlled level and should not be interpreted as a general Super Mario Bros agent.

Current limitations include:

- specialization to World 1-1;
- evaluation over a limited number of deterministic episodes;
- no multi-seed statistical study;
- manually designed reward shaping;
- fixed frame-stack and frame-skip parameters;
- no systematic hyperparameter optimization;
- no cross-level generalization study.

---

## Future Work

Potential extensions include:

- randomized multi-level training;
- comparison of alternative action spaces;
- reward-shaping ablation experiments;
- repeated training across independent random seeds;
- recurrent policies for learned temporal state;
- alternative RL algorithms for discrete visual control;
- systematic PPO hyperparameter search;
- broader quantitative evaluation across levels.

---

## Author

**Pablo Nieto Pareja**

Robotics Engineer — Industrial Robotics · Autonomous Systems · Robot Simulation · PLC · Python

- GitHub: [@pablonietopareja](https://github.com/pablonietopareja)
- LinkedIn: [Pablo Nieto Pareja](https://www.linkedin.com/in/pablo-nieto-pareja/)

---

## Disclaimer

This is an independent educational and portfolio project focused on reinforcement learning.

**Super Mario Bros**, Mario, Nintendo, and related names, characters, imagery, and game assets are trademarks and intellectual property of their respective owners. This repository is not affiliated with, endorsed by, or sponsored by Nintendo.
