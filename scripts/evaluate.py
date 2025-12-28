"""
Evaluation and visualization script for trained SB3 agents.

Usage:
    python -m stable_baselines.evaluate --algo ddpg --episodes 10
    python -m stable_baselines.evaluate --algo td3 --render
    python -m stable_baselines.evaluate --algo sac --save-animation

Visualization pattern reused from main.py
"""

import os
import argparse

import numpy as np
import gymnasium as gym
import panda_gym
from numpngw import write_apng

from .config import ALGORITHMS, ENV_ID, CHECKPOINT_DIR


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate trained SB3 agent")
    parser.add_argument(
        "--algo",
        type=str,
        default="ddpg",
        choices=list(ALGORITHMS.keys()),
        help="Algorithm to evaluate (default: ddpg)",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to model file (default: ckp/sb3/{algo}/best_model.zip)",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=10,
        help="Number of evaluation episodes (default: 10)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=200,
        help="Maximum steps per episode (default: 200)",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Render environment in real-time (human mode)",
    )
    parser.add_argument(
        "--save-animation",
        action="store_true",
        help="Save animation as PNG (reuses main.py pattern)",
    )
    parser.add_argument(
        "--animation-path",
        type=str,
        default=None,
        help="Path for animation output (default: anim_{algo}.png)",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        default=True,
        help="Use deterministic actions (default: True)",
    )
    return parser.parse_args()


def load_model(algo_name, env, model_path=None):
    """
    Load a trained SB3 model.

    Args:
        algo_name: Name of the algorithm
        env: Gymnasium environment (required for HER models)
        model_path: Path to model file (optional)

    Returns:
        Loaded SB3 agent
    """
    if model_path is None:
        model_path = os.path.join(CHECKPOINT_DIR, algo_name, "best_model.zip")

    if not os.path.exists(model_path):
        # Try without .zip extension
        if os.path.exists(model_path.replace(".zip", "")):
            model_path = model_path.replace(".zip", "")
        else:
            raise FileNotFoundError(
                f"Model not found at {model_path}\n"
                f"Train a model first: python -m stable_baselines.train --algo {algo_name}"
            )

    AlgoClass = ALGORITHMS[algo_name]
    # Pass env for HER compatibility
    agent = AlgoClass.load(model_path, env=env)
    print(f"Loaded model from: {model_path}")
    return agent


def evaluate_agent(agent, env, n_episodes=10, max_steps=200, deterministic=True):
    """
    Evaluate agent performance.

    Args:
        agent: Trained SB3 agent
        env: Gymnasium environment
        n_episodes: Number of episodes to run
        max_steps: Maximum steps per episode
        deterministic: Whether to use deterministic actions

    Returns:
        dict with evaluation metrics
    """
    episode_rewards = []
    episode_lengths = []
    episode_successes = []

    for ep in range(n_episodes):
        obs, info = env.reset()
        episode_reward = 0
        step = 0

        for step in range(max_steps):
            action, _ = agent.predict(obs, deterministic=deterministic)
            obs, reward, done, truncated, info = env.step(action)
            episode_reward += reward

            if done or truncated:
                break

        episode_rewards.append(episode_reward)
        episode_lengths.append(step + 1)

        # Check for success (goal-conditioned environments)
        if "is_success" in info:
            episode_successes.append(info["is_success"])
            success_str = "SUCCESS" if info["is_success"] else "FAILED"
        else:
            success_str = ""

        print(f"Episode {ep + 1}/{n_episodes}: "
              f"reward={episode_reward:.2f}, steps={step + 1} {success_str}")

    metrics = {
        "mean_reward": np.mean(episode_rewards),
        "std_reward": np.std(episode_rewards),
        "mean_length": np.mean(episode_lengths),
        "min_reward": np.min(episode_rewards),
        "max_reward": np.max(episode_rewards),
    }

    if episode_successes:
        metrics["success_rate"] = np.mean(episode_successes)

    return metrics


def create_animation(agent, env, output_path, max_steps=200, deterministic=True):
    """
    Create animation of agent behavior (reused pattern from main.py).

    Args:
        agent: Trained SB3 agent
        env: Gymnasium environment with render_mode="rgb_array"
        output_path: Path to save animation
        max_steps: Maximum steps to record
        deterministic: Whether to use deterministic actions
    """
    print(f"\nRecording animation ({max_steps} steps max)...")

    images = []
    obs, info = env.reset()
    images.append(env.render())

    for step in range(max_steps):
        action, _ = agent.predict(obs, deterministic=deterministic)
        obs, reward, done, truncated, info = env.step(action)
        images.append(env.render())

        if done or truncated:
            print(f"Episode ended at step {step + 1}")
            # Reset and continue for smooth animation
            obs, info = env.reset()
            images.append(env.render())

    # Save animation (reused from main.py)
    write_apng(output_path, images, delay=60)
    print(f"Animation saved to: {output_path}")


def main():
    args = parse_args()

    # Set default animation path with algorithm name
    if args.animation_path is None:
        args.animation_path = f"anim_{args.algo}.png"

    print(f"\n{'='*60}")
    print(f"Evaluating {args.algo.upper()} on {ENV_ID}")
    print(f"{'='*60}\n")

    # Determine render mode
    if args.render:
        render_mode = "human"
    elif args.save_animation:
        render_mode = "rgb_array"
    else:
        render_mode = None

    # Create environment first (required for HER models)
    if render_mode is not None:
        env = gym.make(ENV_ID, render_mode=render_mode)
    else:
        env = gym.make(ENV_ID)

    # Load model
    try:
        agent = load_model(args.algo, env, args.model_path)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        env.close()
        return

    # Run evaluation
    if not args.save_animation or args.episodes > 1:
        print(f"\nRunning {args.episodes} evaluation episodes...")
        metrics = evaluate_agent(
            agent, env, args.episodes, args.max_steps, args.deterministic
        )

        print(f"\n{'='*60}")
        print("Evaluation Results:")
        print(f"{'='*60}")
        print(f"Mean reward: {metrics['mean_reward']:.2f} (+/- {metrics['std_reward']:.2f})")
        print(f"Mean episode length: {metrics['mean_length']:.1f}")
        print(f"Min/Max reward: {metrics['min_reward']:.2f} / {metrics['max_reward']:.2f}")
        if "success_rate" in metrics:
            print(f"Success rate: {metrics['success_rate']:.2%}")
        print(f"{'='*60}\n")

    # Create animation if requested
    if args.save_animation:
        # Need rgb_array mode for animation
        env.close()
        env = gym.make(ENV_ID, render_mode="rgb_array")
        create_animation(agent, env, args.animation_path, args.max_steps, args.deterministic)

    env.close()


if __name__ == "__main__":
    main()
