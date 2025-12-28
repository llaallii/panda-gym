"""
Custom callbacks for training monitoring and model checkpointing.

Callbacks:
- WandbCallback: Logs metrics to Weights & Biases
- SaveBestModelCallback: Saves model when success rate improves
- EvalCallback wrapper: Periodic evaluation during training
"""

import os
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy


class WandbCallback(BaseCallback):
    """
    Callback for logging training metrics to Weights & Biases.

    Logs:
    - Episode rewards
    - Episode lengths
    - Success rate (for goal-conditioned envs)
    - Learning rate
    - Loss values (if available)
    """

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.wandb = None

    def _on_training_start(self):
        try:
            import wandb
            self.wandb = wandb
        except ImportError:
            print("Warning: wandb not installed. Skipping W&B logging.")
            self.wandb = None

    def _on_step(self) -> bool:
        if self.wandb is None:
            return True

        # Log episode statistics when available
        if len(self.model.ep_info_buffer) > 0:
            ep_info = self.model.ep_info_buffer[-1]
            log_dict = {
                "train/timesteps": self.num_timesteps,
                "train/episode_reward": ep_info.get("r", 0),
                "train/episode_length": ep_info.get("l", 0),
            }

            # Log success rate for goal-conditioned environments
            if "is_success" in ep_info:
                log_dict["train/success_rate"] = ep_info["is_success"]

            self.wandb.log(log_dict, step=self.num_timesteps)

        return True

    def _on_rollout_end(self):
        if self.wandb is None:
            return

        # Log rollout statistics
        if hasattr(self.model, "logger") and self.model.logger is not None:
            log_dict = {}

            # Try to get loss values
            for key in ["train/actor_loss", "train/critic_loss", "train/ent_coef",
                       "train/policy_loss", "train/value_loss"]:
                try:
                    value = self.model.logger.name_to_value.get(key)
                    if value is not None:
                        log_dict[key] = value
                except:
                    pass

            if log_dict:
                self.wandb.log(log_dict, step=self.num_timesteps)


class SaveBestModelCallback(BaseCallback):
    """
    Callback for saving the best model based on evaluation success rate.

    Saves model to checkpoint directory when success rate improves.
    """

    def __init__(self, eval_env, save_path, eval_freq=10000, n_eval_episodes=10, verbose=1):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.save_path = save_path
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.best_success_rate = -1.0
        self.best_mean_reward = -np.inf

    def _init_callback(self):
        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq == 0:
            # Evaluate the model
            episode_rewards = []
            episode_successes = []

            for _ in range(self.n_eval_episodes):
                obs, info = self.eval_env.reset()
                done = False
                truncated = False
                episode_reward = 0

                while not (done or truncated):
                    action, _ = self.model.predict(obs, deterministic=True)
                    obs, reward, done, truncated, info = self.eval_env.step(action)
                    episode_reward += reward

                episode_rewards.append(episode_reward)
                if "is_success" in info:
                    episode_successes.append(info["is_success"])

            mean_reward = np.mean(episode_rewards)
            success_rate = np.mean(episode_successes) if episode_successes else 0.0

            if self.verbose > 0:
                print(f"Eval at {self.num_timesteps} steps: "
                      f"mean_reward={mean_reward:.2f}, success_rate={success_rate:.2%}")

            # Save if success rate improved (or reward if no success info)
            if episode_successes:
                if success_rate > self.best_success_rate:
                    self.best_success_rate = success_rate
                    self.model.save(self.save_path)
                    if self.verbose > 0:
                        print(f"New best model saved! Success rate: {success_rate:.2%}")
            else:
                if mean_reward > self.best_mean_reward:
                    self.best_mean_reward = mean_reward
                    self.model.save(self.save_path)
                    if self.verbose > 0:
                        print(f"New best model saved! Mean reward: {mean_reward:.2f}")

        return True


def create_eval_callback(eval_env, algo_name, log_path, eval_freq=10000, n_eval_episodes=10):
    """
    Create an EvalCallback with logging for periodic evaluation.

    Args:
        eval_env: Environment for evaluation
        algo_name: Algorithm name for save path
        log_path: Base path for logs
        eval_freq: Evaluation frequency in timesteps
        n_eval_episodes: Number of episodes per evaluation

    Returns:
        EvalCallback instance
    """
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=f"ckp/sb3/{algo_name}",
        log_path=log_path,
        eval_freq=eval_freq,
        n_eval_episodes=n_eval_episodes,
        deterministic=True,
        render=False,
    )
    return eval_callback
