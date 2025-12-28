"""
Comparison script for evaluating and comparing multiple SB3 algorithms.

Usage:
    python -m scripts.compare --episodes 20
    python -m scripts.compare --episodes 20 --save-plot --save-csv
    python -m scripts.compare --algos ddpg td3 sac tqc --episodes 50

Supports 10 algorithms: DDPG, TD3, SAC, PPO, A2C, TQC, TRPO, ARS, RecurrentPPO, CrossQ
"""

import os
import argparse
from typing import Dict
from datetime import datetime

import numpy as np
import gymnasium as gym
import panda_gym

from .config import ALGORITHMS, ENV_ID, CHECKPOINT_DIR, ALGO_DESCRIPTIONS, OFF_POLICY_ALGOS


def parse_args():
    parser = argparse.ArgumentParser(description="Compare SB3 algorithms on PandaReach-v3")
    parser.add_argument(
        "--algos",
        type=str,
        nargs="+",
        default=None,  # Will use all available algorithms
        help="Algorithms to compare (default: all available)",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=20,
        help="Number of evaluation episodes per algorithm (default: 20)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=200,
        help="Maximum steps per episode (default: 200)",
    )
    parser.add_argument(
        "--save-plot",
        action="store_true",
        help="Save comparison plot as PNG",
    )
    parser.add_argument(
        "--plot-path",
        type=str,
        default="comparison.png",
        help="Path for comparison plot (default: comparison.png)",
    )
    parser.add_argument(
        "--save-csv",
        action="store_true",
        help="Save comparison results as CSV",
    )
    parser.add_argument(
        "--csv-path",
        type=str,
        default="comparison_results.csv",
        help="Path for CSV output (default: comparison_results.csv)",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Render best algorithm after comparison",
    )
    return parser.parse_args()


def load_model(algo_name: str, env):
    """Load a trained model for the given algorithm."""
    model_path = os.path.join(CHECKPOINT_DIR, algo_name, "best_model.zip")

    if not os.path.exists(model_path):
        model_path = model_path.replace(".zip", "")
        if not os.path.exists(model_path):
            return None

    if algo_name not in ALGORITHMS:
        print(f"  Algorithm {algo_name} not available (install sb3-contrib?)")
        return None

    AlgoClass = ALGORITHMS[algo_name]
    try:
        agent = AlgoClass.load(model_path, env=env)
        return agent
    except Exception as e:
        print(f"Error loading {algo_name}: {e}")
        return None


def evaluate_algorithm(agent, env, n_episodes: int, max_steps: int) -> Dict:
    """Evaluate an algorithm and return metrics."""
    episode_rewards = []
    episode_lengths = []
    episode_successes = []

    for ep in range(n_episodes):
        obs, info = env.reset()
        episode_reward = 0

        for step in range(max_steps):
            action, _ = agent.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            episode_reward += reward

            if done or truncated:
                break

        episode_rewards.append(episode_reward)
        episode_lengths.append(step + 1)

        if "is_success" in info:
            episode_successes.append(float(info["is_success"]))

    metrics = {
        "rewards": episode_rewards,
        "lengths": episode_lengths,
        "successes": episode_successes,
        "mean_reward": np.mean(episode_rewards),
        "std_reward": np.std(episode_rewards),
        "min_reward": np.min(episode_rewards),
        "max_reward": np.max(episode_rewards),
        "mean_length": np.mean(episode_lengths),
        "std_length": np.std(episode_lengths),
        "success_rate": np.mean(episode_successes) if episode_successes else 0.0,
    }

    return metrics


def print_comparison_table(results: Dict[str, Dict], episodes: int):
    """Print a detailed formatted comparison table."""

    # Sort by success rate, then by mean reward
    sorted_algos = sorted(
        results.keys(),
        key=lambda x: (results[x]["success_rate"], results[x]["mean_reward"]),
        reverse=True
    )

    # Header
    print("\n" + "=" * 100)
    print("ALGORITHM COMPARISON RESULTS")
    print(f"Environment: {ENV_ID} | Episodes: {episodes}")
    print("=" * 100)

    # Table header
    print(f"\n{'Rank':<6} {'Algorithm':<15} {'Type':<12} {'Success':>10} {'Mean Rew':>12} {'Std Rew':>10} {'Steps':>8} {'HER':>6}")
    print("-" * 85)

    for rank, algo in enumerate(sorted_algos, 1):
        metrics = results[algo]
        algo_type = "Off-policy" if algo in OFF_POLICY_ALGOS else "On-policy"
        her_support = "Yes" if algo in OFF_POLICY_ALGOS else "No"

        print(f"{rank:<6} "
              f"{algo.upper():<15} "
              f"{algo_type:<12} "
              f"{metrics['success_rate']:>9.1%} "
              f"{metrics['mean_reward']:>12.2f} "
              f"{metrics['std_reward']:>10.2f} "
              f"{metrics['mean_length']:>8.1f} "
              f"{her_support:>6}")

    print("-" * 85)

    # Winner summary
    best_algo = sorted_algos[0]
    print(f"\n{'='*40}")
    print(f"BEST ALGORITHM: {best_algo.upper()}")
    print(f"{'='*40}")
    print(f"Full Name: {ALGO_DESCRIPTIONS.get(best_algo, 'N/A')}")
    print(f"Success Rate: {results[best_algo]['success_rate']:.1%}")
    print(f"Mean Reward: {results[best_algo]['mean_reward']:.2f} (+/- {results[best_algo]['std_reward']:.2f})")
    print(f"Mean Steps: {results[best_algo]['mean_length']:.1f}")
    print(f"Type: {'Off-policy with HER' if best_algo in OFF_POLICY_ALGOS else 'On-policy'}")
    print("=" * 100 + "\n")

    return best_algo, sorted_algos


def save_csv_results(results: Dict[str, Dict], sorted_algos: list, filepath: str, episodes: int):
    """Save comparison results to CSV file."""
    with open(filepath, 'w') as f:
        # Header
        f.write("Rank,Algorithm,Full Name,Type,HER Support,Success Rate,Mean Reward,Std Reward,Min Reward,Max Reward,Mean Steps,Std Steps\n")

        for rank, algo in enumerate(sorted_algos, 1):
            metrics = results[algo]
            algo_type = "Off-policy" if algo in OFF_POLICY_ALGOS else "On-policy"
            her_support = "Yes" if algo in OFF_POLICY_ALGOS else "No"
            full_name = ALGO_DESCRIPTIONS.get(algo, algo.upper())

            f.write(f"{rank},{algo.upper()},{full_name},{algo_type},{her_support},"
                   f"{metrics['success_rate']:.4f},{metrics['mean_reward']:.4f},"
                   f"{metrics['std_reward']:.4f},{metrics['min_reward']:.4f},"
                   f"{metrics['max_reward']:.4f},{metrics['mean_length']:.2f},"
                   f"{metrics['std_length']:.2f}\n")

    print(f"Results saved to: {filepath}")


def create_comparison_plot(results: Dict[str, Dict], sorted_algos: list, save_path: str):
    """Create and save an enhanced comparison plot."""
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        print("Warning: matplotlib not installed. Run 'pip install matplotlib' for plots.")
        return

    n_algos = len(sorted_algos)

    # Color scheme - different colors for off-policy vs on-policy
    colors = []
    for algo in sorted_algos:
        if algo in OFF_POLICY_ALGOS:
            colors.append('#2ecc71')  # Green for off-policy
        else:
            colors.append('#3498db')  # Blue for on-policy

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'Algorithm Comparison on {ENV_ID}', fontsize=14, fontweight='bold')

    # 1. Success Rate Bar Chart (sorted)
    ax1 = axes[0, 0]
    success_rates = [results[a]["success_rate"] * 100 for a in sorted_algos]
    bars1 = ax1.barh(range(n_algos), success_rates, color=colors)
    ax1.set_yticks(range(n_algos))
    ax1.set_yticklabels([a.upper() for a in sorted_algos])
    ax1.set_xlabel("Success Rate (%)")
    ax1.set_title("Success Rate (Sorted)")
    ax1.set_xlim(0, 105)
    ax1.invert_yaxis()
    for i, (bar, rate) in enumerate(zip(bars1, success_rates)):
        ax1.text(rate + 1, i, f'{rate:.1f}%', va='center', fontsize=9)

    # 2. Mean Reward Bar Chart
    ax2 = axes[0, 1]
    mean_rewards = [results[a]["mean_reward"] for a in sorted_algos]
    std_rewards = [results[a]["std_reward"] for a in sorted_algos]
    bars2 = ax2.barh(range(n_algos), mean_rewards, xerr=std_rewards, color=colors, capsize=3)
    ax2.set_yticks(range(n_algos))
    ax2.set_yticklabels([a.upper() for a in sorted_algos])
    ax2.set_xlabel("Mean Reward")
    ax2.set_title("Mean Reward (with std)")
    ax2.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
    ax2.invert_yaxis()

    # 3. Box Plot of Rewards
    ax3 = axes[1, 0]
    reward_data = [results[a]["rewards"] for a in sorted_algos]
    bp = ax3.boxplot(reward_data, labels=[a.upper() for a in sorted_algos],
                     patch_artist=True, vert=True)
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax3.set_ylabel("Episode Reward")
    ax3.set_title("Reward Distribution")
    ax3.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45, ha='right')

    # 4. Mean Steps Bar Chart
    ax4 = axes[1, 1]
    mean_steps = [results[a]["mean_length"] for a in sorted_algos]
    bars4 = ax4.barh(range(n_algos), mean_steps, color=colors)
    ax4.set_yticks(range(n_algos))
    ax4.set_yticklabels([a.upper() for a in sorted_algos])
    ax4.set_xlabel("Mean Episode Steps")
    ax4.set_title("Mean Steps to Complete (lower = faster)")
    ax4.invert_yaxis()

    # Add legend
    off_policy_patch = mpatches.Patch(color='#2ecc71', label='Off-policy (HER)')
    on_policy_patch = mpatches.Patch(color='#3498db', label='On-policy')
    fig.legend(handles=[off_policy_patch, on_policy_patch], loc='upper right',
               bbox_to_anchor=(0.98, 0.98))

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Comparison plot saved to: {save_path}")
    plt.close()


def render_best_algorithm(algo_name: str, n_episodes: int = 3):
    """Render the best algorithm in human mode."""
    print(f"\nRendering {algo_name.upper()} for {n_episodes} episodes...")

    env = gym.make(ENV_ID, render_mode="human")
    agent = load_model(algo_name, env)

    if agent is None:
        print(f"Could not load {algo_name} model for rendering.")
        env.close()
        return

    for ep in range(n_episodes):
        obs, info = env.reset()
        episode_reward = 0
        done = False
        truncated = False

        while not (done or truncated):
            action, _ = agent.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            episode_reward += reward

        success = "SUCCESS" if info.get("is_success", False) else "FAILED"
        print(f"Episode {ep + 1}: reward={episode_reward:.2f} {success}")

    env.close()


def main():
    args = parse_args()

    # Default to all available algorithms if none specified
    if args.algos is None:
        args.algos = list(ALGORITHMS.keys())

    print(f"\n{'=' * 60}")
    print(f"Comparing {len(args.algos)} Algorithms on {ENV_ID}")
    print(f"Episodes per algorithm: {args.episodes}")
    print(f"{'=' * 60}\n")

    # Create environment
    env = gym.make(ENV_ID)

    results = {}
    available_algos = []

    for algo in args.algos:
        if algo not in ALGORITHMS:
            print(f"Skipping {algo} - not available (install sb3-contrib?)")
            continue

        print(f"Loading {algo.upper()}...", end=" ")
        agent = load_model(algo, env)

        if agent is None:
            print(f"NOT FOUND - skipping")
            print(f"  Train first: python -m scripts.train --algo {algo}")
            continue

        print("OK")
        available_algos.append(algo)

        print(f"Evaluating {algo.upper()} ({args.episodes} episodes)...")
        metrics = evaluate_algorithm(agent, env, args.episodes, args.max_steps)
        results[algo] = metrics

        print(f"  Success rate: {metrics['success_rate']:.1%}, "
              f"Mean reward: {metrics['mean_reward']:.2f}\n")

    env.close()

    if not results:
        print("\nNo trained models found. Train some models first:")
        for algo in args.algos[:5]:  # Show first 5
            print(f"  python -m scripts.train --algo {algo} --timesteps 300000")
        return

    # Print comparison table
    best_algo, sorted_algos = print_comparison_table(results, args.episodes)

    # Save CSV if requested
    if args.save_csv:
        save_csv_results(results, sorted_algos, args.csv_path, args.episodes)

    # Create plot if requested
    if args.save_plot:
        create_comparison_plot(results, sorted_algos, args.plot_path)

    # Render best algorithm if requested
    if args.render and best_algo:
        render_best_algorithm(best_algo, n_episodes=3)


if __name__ == "__main__":
    main()
