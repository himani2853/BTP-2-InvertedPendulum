import gymnasium as gym
from stable_baselines3 import PPO
import torch
import os

if __name__ == "__main__":
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print("✅ Using device:", device)

    env = gym.make("InvertedPendulum-v5", render_mode=None)
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        clip_range=0.2,
        policy_kwargs=dict(net_arch=[128, 128]),
        device=device
    )
    # model.learn(total_timesteps=50000)
    model.learn(total_timesteps=500000)
    os.makedirs("../experts", exist_ok=True)
    # model.save("../experts/ppo_invertedpendulum_50k")
    model.save("../experts/ppo_invertedpendulum_500k")
    print("✅ Expert PPO model saved at ../experts/")
