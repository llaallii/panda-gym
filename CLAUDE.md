# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Train DDPG agent with HER (1500 episodes by default)
python training/ddpg_her.py

# Train TD3 agent with HER (1500 episodes by default)
python training/td3_her_training.py

# Run trained agent and generate animation
python main.py
```

## Dependencies

- TensorFlow/Keras for neural networks
- gymnasium with panda_gym for PandaReach-v3 environment
- numpy, numpngw for numerical ops and animation export

## Architecture

This project implements DDPG and TD3 algorithms with Hindsight Experience Replay for controlling a 7-DOF Panda robot arm in a reaching task.

**Core Components:**
- `agents/ddpg.py`, `agents/td3.py` - Agent classes containing hyperparameters at module level (alpha, beta, gamma, tau, batch_size, noise_factor)
- `utils/networks.py` - Actor (512→256→256→n_actions with tanh) and Critic (512→256→256→1) networks
- `utils/HER.py` - Hindsight Experience Replay with k=4 future goal sampling
- `replay_memory/ReplayBuffer.py` - Circular buffer for experience storage

**Training Flow:**
1. Agent interacts with PandaReach-v3 environment
2. Experiences stored in replay buffer
3. After each episode, HER augments buffer with relabeled goals
4. Agent learns from batched samples (64 optimization steps per episode)

**Model Checkpoints:** Saved to `ckp/{ddpg|TD3}/` as .h5 weight files

## Key Configuration

- Hyperparameters: Edit constants at top of agent files
- Network architecture: Modify layer sizes in `utils/networks.py`
- Training episodes: Change `n_games` in training scripts
- HER future sampling: Adjust `k` parameter in `utils/HER.py`
