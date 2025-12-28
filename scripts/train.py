"""
Unified training script for all SB3 algorithms.

Usage:
    python -m stable_baselines.train --algo ddpg --timesteps 300000
    python -m stable_baselines.train --algo td3 --timesteps 300000 --wandb
    python -m stable_baselines.train --algo ppo --timesteps 300000

Supported algorithms: ddpg, td3, sac, ppo, a2c
"""

import os
import argparse
from datetime import datetime

import gymnasium as gym
import panda_gym

from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.her.her_replay_buffer import HerReplayBuffer

from .config import (
    ALGORITHMS,
    HYPERPARAMS,
    POLICY_KWARGS,
    HER_KWARGS,
    OFF_POLICY_ALGOS,
    ENV_ID,
    DEFAULT_TIMESTEPS,
    CHECKPOINT_DIR,
    LOG_DIR,
)
from .callbacks import WandbCallback, SaveBestModelCallback


def parse_args():
    parser = argparse.ArgumentParser(description="Train SB3 agent on PandaReach-v3")
    parser.add_argument(
        "--algo",
        type=str,
        default="ddpg",
        choices=list(ALGORITHMS.keys()),
        help="Algorithm to use (default: ddpg)",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=DEFAULT_TIMESTEPS,
        help=f"Total training timesteps (default: {DEFAULT_TIMESTEPS})",
    )
    parser.add_argument(
        "--wandb",
        action="store_true",
        help="Enable Weights & Biases logging",
    )
    parser.add_argument(
        "--wandb-project",
        type=str,
        default="panda-reach-sb3",
        help="W&B project name (default: panda-reach-sb3)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--eval-freq",
        type=int,
        default=10000,
        help="Evaluation frequency in timesteps (default: 10000)",
    )
    parser.add_argument(
        "--no-her",
        action="store_true",
        help="Disable HER for off-policy algorithms",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Render environment during evaluation (human mode)",
    )
    return parser.parse_args()


def setup_wandb(args, run_name):
    """Initialize Weights & Biases logging."""
    try:
        import wandb

        config = {
            "algorithm": args.algo,
            "timesteps": args.timesteps,
            "seed": args.seed,
            "env": ENV_ID,
            "hyperparams": HYPERPARAMS[args.algo],
            "policy_kwargs": POLICY_KWARGS[args.algo],
        }

        if args.algo in OFF_POLICY_ALGOS and not args.no_her:
            config["her_kwargs"] = HER_KWARGS

        wandb.init(
            project=args.wandb_project,
            name=run_name,
            config=config,
            sync_tensorboard=True,
        )
        print(f"W&B initialized: {wandb.run.url}")
        return True
    except ImportError:
        print("Warning: wandb not installed. Run 'pip install wandb' to enable.")
        return False


def create_env(render_mode=None):
    """Create the PandaReach-v3 environment."""
    if render_mode is not None:
        env = gym.make(ENV_ID, render_mode=render_mode)
    else:
        env = gym.make(ENV_ID)
    return env


def create_agent(algo_name, env, tensorboard_log, seed=None, use_her=True):
    """
    Create an SB3 agent with the specified algorithm.

    Args:
        algo_name: Name of the algorithm (ddpg, td3, sac, ppo, a2c)
        env: Gymnasium environment
        tensorboard_log: Path for TensorBoard logs
        seed: Random seed
        use_her: Whether to use HER (only for off-policy algorithms)

    Returns:
        SB3 agent instance
    """
    AlgoClass = ALGORITHMS[algo_name]
    hyperparams = HYPERPARAMS[algo_name].copy()
    policy_kwargs = POLICY_KWARGS[algo_name].copy()

    # Common arguments
    agent_kwargs = {
        "policy": "MultiInputPolicy",  # For dict observation spaces
        "env": env,
        "policy_kwargs": policy_kwargs,
        "tensorboard_log": tensorboard_log,
        "verbose": 1,
        "seed": seed,
        **hyperparams,
    }

    # Add HER for off-policy algorithms
    if algo_name in OFF_POLICY_ALGOS and use_her:
        agent_kwargs["replay_buffer_class"] = HerReplayBuffer
        agent_kwargs["replay_buffer_kwargs"] = HER_KWARGS.copy()
        print(f"Using HER with n_sampled_goal={HER_KWARGS['n_sampled_goal']}")

    agent = AlgoClass(**agent_kwargs)
    return agent


def main():
    args = parse_args()

    # Create run name with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{args.algo}_{timestamp}"

    # Setup directories
    tensorboard_log = os.path.join(LOG_DIR, run_name)
    checkpoint_path = os.path.join(CHECKPOINT_DIR, args.algo, "best_model")
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Training {args.algo.upper()} on {ENV_ID}")
    print(f"{'='*60}")
    print(f"Timesteps: {args.timesteps:,}")
    print(f"Seed: {args.seed}")
    print(f"TensorBoard: {tensorboard_log}")
    print(f"Checkpoints: {checkpoint_path}")
    print(f"{'='*60}\n")

    # Initialize W&B if requested
    wandb_enabled = False
    if args.wandb:
        wandb_enabled = setup_wandb(args, run_name)

    # Create environments
    env = create_env()
    # Use human render mode for eval_env if --render is set
    eval_render_mode = "human" if args.render else None
    eval_env = create_env(render_mode=eval_render_mode)

    # Determine if HER should be used
    use_her = args.algo in OFF_POLICY_ALGOS and not args.no_her

    # Create agent
    agent = create_agent(
        args.algo,
        env,
        tensorboard_log,
        seed=args.seed,
        use_her=use_her,
    )

    # Setup callbacks
    callbacks = []

    # Evaluation callback
    eval_callback = SaveBestModelCallback(
        eval_env=eval_env,
        save_path=checkpoint_path,
        eval_freq=args.eval_freq,
        n_eval_episodes=10,
        verbose=1,
    )
    callbacks.append(eval_callback)

    # W&B callback
    if wandb_enabled:
        callbacks.append(WandbCallback())

    callback_list = CallbackList(callbacks)

    # Train
    print(f"\nStarting training for {args.timesteps:,} timesteps...")
    print(f"Hyperparameters: {HYPERPARAMS[args.algo]}")
    if use_her:
        print(f"HER config: {HER_KWARGS}")
    print()

    try:
        agent.learn(
            total_timesteps=args.timesteps,
            callback=callback_list,
            progress_bar=True,
        )
    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")

    # Save final model
    final_model_path = os.path.join(CHECKPOINT_DIR, args.algo, "final_model")
    agent.save(final_model_path)
    print(f"\nFinal model saved to: {final_model_path}")

    # Cleanup
    env.close()
    eval_env.close()

    if wandb_enabled:
        import wandb
        wandb.finish()

    print(f"\n{'='*60}")
    print("Training complete!")
    print(f"Best model: {checkpoint_path}.zip")
    print(f"Final model: {final_model_path}.zip")
    print(f"TensorBoard logs: {tensorboard_log}")
    print(f"\nTo view TensorBoard: tensorboard --logdir {LOG_DIR}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
