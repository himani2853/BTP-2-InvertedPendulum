import gymnasium as gym
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch import nn
import os
import pandas as pd

# ---------------- CONFIG ----------------
# ---------------- CONFIG ----------------
RATIOS = [(1.0, 0.0), (0.9, 0.1), (0.7, 0.3), (0.5, 0.5), (0.3, 0.7), (0.1, 0.9), (0.0, 1.0)]
# RATIOS = [(0.9, 0.1), (0.7, 0.3), (0.5, 0.5), (0.3, 0.7), (0.1, 0.9)]
# BC_DIR = "../models/bc_offline_100epoch_512_8"
# PPO_DIR = "../models/ppo_online_100epoch_512_8"
BC_DIR = "../models/bc_offline_100epoch_512_8_final"
PPO_DIR = "../models/ppo_online_100epoch_512_8_final"
ENV_NAME = "InvertedPendulum-v5"

NUM_EPISODES = 30
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
print(f"✅ Using device: {DEVICE}")

# ---------------- ActorCritic Definition ----------------
# (Must be identical to the one in train_ppo_hybrid.py)
class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, action_dim)
        )
        self.critic = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 1)
        )
    def act(self, state):
        with torch.no_grad():
            # Use self.actor, which is what 'act' is for
            action = self.actor(state)
        return action
    def forward(self, state):
        action = self.actor(state)
        value = self.critic(state)
        return action, value

# ---------------- Evaluation Helper ----------------
def evaluate_policy(policy, env_name, num_episodes=30):
    env = gym.make(env_name)
    returns = []
    for ep in range(num_episodes):
        obs, _ = env.reset()
        done = False
        total_r = 0
        while not done:
            state = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(DEVICE)
            # Use the .act() method which correctly uses the actor
            action = policy.act(state).cpu().numpy()[0]
            
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_r += reward
        returns.append(total_r)
    return np.mean(returns), np.std(returns)

# ---------------- Main Loop ----------------
results = []
for real_frac, synth_frac in RATIOS:
    REAL_PER = int(real_frac * 100)
    SYNTH_PER = int(synth_frac * 100)
    ratio_name = f"{REAL_PER}r_{SYNTH_PER}s"
    
    print(f"\n--- Evaluating Models for Ratio: {ratio_name} ---")
    
    BC_MODEL_PATH = f"{BC_DIR}/bc_policy_{ratio_name}.pth"
    PPO_MODEL_PATH = f"{PPO_DIR}/ppo_finetuned_{ratio_name}.pth"

    # --- 1. Evaluate BC (Offline) Model ---
    if os.path.exists(BC_MODEL_PATH):
        ckpt = torch.load(BC_MODEL_PATH, map_location=DEVICE)
        state_dim, action_dim = ckpt["state_dim"], ckpt["action_dim"]
        
        bc_policy = ActorCritic(state_dim, action_dim).to(DEVICE)
        # Load *only* the actor weights
        bc_policy.actor.load_state_dict(ckpt["state_dict"])
        bc_policy.eval()
        
        mean_r, std_r = evaluate_policy(bc_policy, ENV_NAME, NUM_EPISODES)
        print(f"  Offline BC: Avg Reward = {mean_r:.2f} ± {std_r:.2f}")
        results.append({"Ratio": ratio_name, "Type": "Offline BC", "MeanReward": mean_r})
    else:
        print(f"  Offline BC: Model not found, skipping.")

    # --- 2. Evaluate PPO (Online) Model ---
    if os.path.exists(PPO_MODEL_PATH):
        ckpt = torch.load(PPO_MODEL_PATH, map_location=DEVICE)
        state_dim, action_dim = ckpt["state_dim"], ckpt["action_dim"]
        
        ppo_policy = ActorCritic(state_dim, action_dim).to(DEVICE)
        # Load the *entire* ActorCritic state dict
        ppo_policy.actor.load_state_dict(ckpt["state_dict"])
        ppo_policy.eval()
        
        mean_r, std_r = evaluate_policy(ppo_policy, ENV_NAME, NUM_EPISODES)
        print(f"  Online PPO: Avg Reward = {mean_r:.2f} ± {std_r:.2f}")
        results.append({"Ratio": ratio_name, "Type": "Online PPO", "MeanReward": mean_r})
    else:
        print(f"  Online PPO: Model not found, skipping.")

# ---------------- Final Report ----------------
print("\n🎉 --- Experiment Complete --- 🎉")
if results:
    df = pd.DataFrame(results)
    
    # Pivot for easy comparison
    pivot_df = df.pivot(index="Ratio", columns="Type", values="MeanReward")
    # Reorder rows to match your list
    ratio_order = [f"{int(r*100)}r_{int(s*100)}s" for r,s in RATIOS]
    pivot_df = pivot_df.reindex(ratio_order)
    
    print("\nFinal Results Summary (Mean Reward):")
    print(pivot_df.to_string(float_format="%.2f"))

    # --- Plotting ---
    try:
        ax = pivot_df.plot(
            # kind="bar",
            kind="line",  # <-- CHANGED
            marker="o",   # <-- ADDED
            figsize=(12, 7),
            rot=0,
            title="Agent Performance vs. Real/Synthetic Data Ratio"
        )
        ax.set_ylabel("Mean Episodic Reward")
        ax.set_xlabel("Data Ratio (Real % / Synthetic %)")
        plt.tight_layout()
        plt.savefig("final_experiment_comparison_allofit.png")
        print("\n📈 Saved comparison plot to 'final_experiment_comparison_allofit.png'")
    except ImportError:
        print("\nSkipping plot: `pandas` or `matplotlib` not fully available.")
else:
    print("No results were collected. Check model paths.")