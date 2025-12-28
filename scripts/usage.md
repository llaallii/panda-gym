# Train DDPG with HER + TensorBoard
python -m scripts.train --algo ddpg --timesteps 300000

# Train with W&B logging
python -m scripts.train --algo td3 --timesteps 300000 --wandb

# Train PPO (no HER - on-policy)
python -m scripts.train --algo ppo --timesteps 300000

# Evaluate and create animation
python -m scripts.evaluate --algo ddpg --episodes 10 --save-animation

# View TensorBoard
tensorboard --logdir logs/






# Train DDPG with HER (with rendering during evaluation)
python -m scripts.train --algo ddpg --timesteps 300000 --render

# Train TD3 with HER
python -m scripts.train --algo td3 --timesteps 300000 --render

# Train PPO (no HER - on-policy algorithm)
python -m scripts.train --algo ppo --timesteps 300000 --render



# For quick testing, use fewer timesteps
python -m scripts.train --algo ddpg --timesteps 50000 --render
python -m scripts.train --algo td3 --timesteps 50000 --render
python -m scripts.train --algo ppo --timesteps 50000 --render




# Compare with 20 episodes each
python -m scripts.compare --episodes 20

# Compare with plot
python -m scripts.compare --episodes 20 --save-plot

# Compare and render the best one
python -m scripts.compare --episodes 20 --render



# 1. Train all 3 algorithms (with rendering during eval)
python -m scripts.train --algo ddpg --timesteps 300000 --render
python -m scripts.train --algo td3 --timesteps 300000 --render
python -m scripts.train --algo ppo --timesteps 300000 --render

# 2. Compare all algorithms
python -m scripts.compare --episodes 20 --save-plot

# 3. Save animations for each
python -m scripts.evaluate --algo ddpg --save-animation
python -m scripts.evaluate --algo td3 --save-animation
python -m scripts.evaluate --algo ppo --save-animation

# 4. View TensorBoard logs
tensorboard --logdir logs/




