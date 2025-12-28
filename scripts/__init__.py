"""
Stable Baselines3 implementation for PandaReach-v3 robot arm control.

Supported algorithms:
- DDPG (with HER)
- TD3 (with HER)
- SAC (with HER)
- PPO
- A2C

Usage:
    python -m stable_baselines.train --algo ddpg --timesteps 300000
    python -m stable_baselines.evaluate --algo ddpg --episodes 10
"""

from .config import HYPERPARAMS, POLICY_KWARGS, HER_KWARGS, ALGORITHMS, ENV_ID, CHECKPOINT_DIR
