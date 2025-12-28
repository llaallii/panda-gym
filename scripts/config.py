"""
Configuration and hyperparameters for SB3 algorithms.

Supports 10 algorithms for PandaReach-v3 (continuous action space):
- SB3: DDPG, TD3, SAC, PPO, A2C
- SB3-Contrib: TQC, TRPO, ARS, RecurrentPPO, CrossQ
"""

from stable_baselines3 import DDPG, TD3, SAC, PPO, A2C

# Try to import sb3-contrib algorithms
try:
    from sb3_contrib import TQC, TRPO, ARS, RecurrentPPO, CrossQ
    SB3_CONTRIB_AVAILABLE = True
except ImportError:
    SB3_CONTRIB_AVAILABLE = False
    print("Note: sb3-contrib not installed. Install with: pip install sb3-contrib")
    print("Only basic algorithms (DDPG, TD3, SAC, PPO, A2C) will be available.")

# Algorithm class mapping
ALGORITHMS = {
    "ddpg": DDPG,
    "td3": TD3,
    "sac": SAC,
    "ppo": PPO,
    "a2c": A2C,
}

# Add sb3-contrib algorithms if available
if SB3_CONTRIB_AVAILABLE:
    ALGORITHMS.update({
        "tqc": TQC,
        "trpo": TRPO,
        "ars": ARS,
        "recurrent_ppo": RecurrentPPO,
        "crossq": CrossQ,
    })

# Off-policy algorithms that support HER
OFF_POLICY_ALGOS = {"ddpg", "td3", "sac", "tqc", "crossq"}

# On-policy algorithms (no HER support)
ON_POLICY_ALGOS = {"ppo", "a2c", "trpo", "ars", "recurrent_ppo"}

# Hyperparameters per algorithm
HYPERPARAMS = {
    # === SB3 Main Algorithms ===
    "ddpg": dict(
        learning_rate=0.001,
        gamma=0.99,
        tau=0.005,
        batch_size=64,
        buffer_size=1_000_000,
        learning_starts=100,
        train_freq=1,
        gradient_steps=1,
    ),
    "td3": dict(
        learning_rate=0.001,
        gamma=0.99,
        tau=0.05,
        batch_size=256,
        buffer_size=1_000_000,
        learning_starts=100,
        train_freq=1,
        gradient_steps=1,
        policy_delay=2,
    ),
    "sac": dict(
        learning_rate=0.001,
        gamma=0.99,
        tau=0.005,
        batch_size=256,
        buffer_size=1_000_000,
        learning_starts=100,
        train_freq=1,
        gradient_steps=1,
        ent_coef="auto",
    ),
    "ppo": dict(
        learning_rate=0.0003,
        gamma=0.99,
        batch_size=64,
        n_steps=2048,
        n_epochs=10,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
    ),
    "a2c": dict(
        learning_rate=0.0007,
        gamma=0.99,
        n_steps=5,
        gae_lambda=1.0,
        ent_coef=0.0,
        vf_coef=0.5,
        max_grad_norm=0.5,
    ),
    # === SB3-Contrib Algorithms ===
    "tqc": dict(
        learning_rate=0.001,
        gamma=0.99,
        tau=0.005,
        batch_size=256,
        buffer_size=1_000_000,
        learning_starts=100,
        train_freq=1,
        gradient_steps=1,
        top_quantiles_to_drop_per_net=2,
    ),
    "trpo": dict(
        learning_rate=0.001,
        gamma=0.99,
        batch_size=128,
        n_steps=2048,
        gae_lambda=0.95,
        cg_max_steps=15,
        target_kl=0.01,
    ),
    "ars": dict(
        learning_rate=0.02,
        delta_std=0.05,
        n_delta=8,
        n_top=4,
    ),
    "recurrent_ppo": dict(
        learning_rate=0.0003,
        gamma=0.99,
        batch_size=64,
        n_steps=2048,
        n_epochs=10,
        gae_lambda=0.95,
        clip_range=0.2,
    ),
    "crossq": dict(
        learning_rate=0.001,
        gamma=0.99,
        tau=0.005,
        batch_size=256,
        buffer_size=1_000_000,
        learning_starts=100,
        train_freq=1,
        gradient_steps=1,
    ),
}

# Network architecture (512->256->256)
POLICY_KWARGS = {
    "ddpg": dict(net_arch=[512, 256, 256]),
    "td3": dict(net_arch=[512, 256, 256]),
    "sac": dict(net_arch=[512, 256, 256]),
    "ppo": dict(net_arch=dict(pi=[512, 256, 256], vf=[512, 256, 256])),
    "a2c": dict(net_arch=dict(pi=[512, 256, 256], vf=[512, 256, 256])),
    "tqc": dict(net_arch=[512, 256, 256]),
    "trpo": dict(net_arch=dict(pi=[512, 256, 256], vf=[512, 256, 256])),
    "ars": dict(net_arch=[512, 256, 256]),
    "recurrent_ppo": dict(
        lstm_hidden_size=256,
        net_arch=dict(pi=[256, 256], vf=[256, 256]),
    ),
    "crossq": dict(net_arch=[512, 256, 256]),
}

# HER configuration (for off-policy algorithms)
HER_KWARGS = dict(
    n_sampled_goal=4,
    goal_selection_strategy="future",
)

# Environment configuration
ENV_ID = "PandaReach-v3"

# Training defaults
DEFAULT_TIMESTEPS = 300_000

# Checkpoint paths
CHECKPOINT_DIR = "ckp/sb3"
LOG_DIR = "logs"

# Algorithm descriptions for comparison table
ALGO_DESCRIPTIONS = {
    "ddpg": "Deep Deterministic Policy Gradient",
    "td3": "Twin Delayed DDPG",
    "sac": "Soft Actor-Critic",
    "ppo": "Proximal Policy Optimization",
    "a2c": "Advantage Actor-Critic",
    "tqc": "Truncated Quantile Critics",
    "trpo": "Trust Region Policy Optimization",
    "ars": "Augmented Random Search",
    "recurrent_ppo": "Recurrent PPO (LSTM)",
    "crossq": "Cross Q-Learning",
}
