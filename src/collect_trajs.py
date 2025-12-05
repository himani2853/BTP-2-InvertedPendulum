import gymnasium as gym
from stable_baselines3 import PPO
import numpy as np
import os

def collect_trajectories(model, env, num_episodes=200):
    """Run the policy in the environment and record (s,a,r,s',done) tuples."""
    trajectories = []
    for ep in range(num_episodes):
        obs, _ = env.reset()
        done = False
        episode = []
        while not done:
            action, _ = model.predict(obs, deterministic=False)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            episode.append((obs, action, reward, next_obs, done))
            obs = next_obs
        trajectories.append(episode)
    return trajectories


if __name__ == "__main__":
    # ----------------------------------------------------------
    # Configurations
    # ----------------------------------------------------------
    CHECKPOINTS = [50, 100, 200, 300, 400, 500]   # in thousands
    NUM_EPISODES = 500
    EXPERT_DIR = "../experts"
    SAVE_DIR = "../data"
    os.makedirs(SAVE_DIR, exist_ok=True)

    # ----------------------------------------------------------
    # Environment
    # ----------------------------------------------------------
    env = gym.make("InvertedPendulum-v5", render_mode=None)

    # ----------------------------------------------------------
    # Iterate through checkpoints
    # ----------------------------------------------------------
    for ckpt in CHECKPOINTS:
        model_path = os.path.join(EXPERT_DIR, f"ppo_invertedpendulum_{ckpt}k")
        if not os.path.exists(model_path + ".zip"):
            print(f"⚠️ Skipping {ckpt}k — file not found: {model_path}.zip")
            continue

        print(f"\n🚀 Collecting trajectories for checkpoint {ckpt}k...")
        model = PPO.load(model_path)

        data = collect_trajectories(model, env, num_episodes=NUM_EPISODES)

        # Flatten and save
        flat = [step for ep in data for step in ep]
        save_path = os.path.join(SAVE_DIR, f"expert_trajs_{ckpt}k.npz")
        np.savez_compressed(save_path, steps=np.array(flat, dtype=object))
        print(f"✅ Saved {len(flat):,} transitions to {save_path}")

    print("\n🎯 Finished collecting trajectories for all checkpoints!")
