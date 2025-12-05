import gymnasium as gym
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch import nn
import os
import pandas as pd

# ---------------- CONFIG ----------------
RATIOS = [(1.0, 0.0), (0.9, 0.1), (0.7, 0.3), (0.5, 0.5), (0.3, 0.7), (0.1, 0.9), (0.0, 1.0)]
BC_DIR = "../models/bc_offline_100epoch_512_8_final_seeds"
PPO_DIR = "../models/ppo_online_100epoch_512_8_final_seeds"
ENV_NAME = "InvertedPendulum-v5"

# --- NEW: Add NUM_RUNS ---
NUM_RUNS = 5
NUM_EPISODES = 30
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
print(f"✅ Using device: {DEVICE}")

# ---------------- ActorCritic Definition ----------------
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
            action = self.actor(state)
        return action
    def forward(self, state):
        action = self.actor(state)
        value = self.critic(state)
        return action, value

# ---------------- Evaluation Helper ----------------
# --- MODIFIED: Add run_seed for reproducible evaluation ---
def evaluate_policy(policy, env_name, num_episodes=30, run_seed=0):
    env = gym.make(env_name)
    returns = []
    
    # --- NEW: Set seeds for evaluation ---
    torch.manual_seed(run_seed)
    np.random.seed(run_seed)
    
    for ep in range(num_episodes):
        obs, _ = env.reset(seed=run_seed * 100 + ep) # Unique seed per episode
        done = False
        total_r = 0
        while not done:
            state = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(DEVICE)
            action = policy.act(state).cpu().numpy()[0]
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_r += reward
        returns.append(total_r)
    return np.mean(returns), np.std(returns)

# ---------------- Main Loop ----------------
results = []
# --- NEW: Outer loop for each run ---
for run_idx in range(NUM_RUNS):
    print(f"\n--- EVALUATING RUN {run_idx+1}/{NUM_RUNS} ---")

    for real_frac, synth_frac in RATIOS:
        REAL_PER = int(real_frac * 100)
        SYNTH_PER = int(synth_frac * 100)
        ratio_name = f"{REAL_PER}r_{SYNTH_PER}s"
        
        # --- MODIFIED: Update print statement ---
        print(f"\n--- Evaluating Models for Ratio: {ratio_name} (Run {run_idx}) ---")
        
        # --- MODIFIED: Add run_idx to filenames ---
        BC_MODEL_PATH = f"{BC_DIR}/bc_policy_{ratio_name}_run{run_idx}.pth"
        PPO_MODEL_PATH = f"{PPO_DIR}/ppo_finetuned_{ratio_name}_run{run_idx}.pth"

        # --- 1. Evaluate BC (Offline) Model ---
        if os.path.exists(BC_MODEL_PATH):
            ckpt = torch.load(BC_MODEL_PATH, map_location=DEVICE)
            state_dim, action_dim = ckpt["state_dim"], ckpt["action_dim"]
            
            bc_policy = ActorCritic(state_dim, action_dim).to(DEVICE)
            bc_policy.actor.load_state_dict(ckpt["state_dict"])
            bc_policy.eval()
            
            # --- MODIFIED: Pass seed to eval function ---
            mean_r, std_r = evaluate_policy(bc_policy, ENV_NAME, NUM_EPISODES, run_seed=run_idx)
            print(f"  Offline BC: Avg Reward = {mean_r:.2f} ± {std_r:.2f}")
            # --- MODIFIED: Add Run index to results ---
            results.append({"Run": run_idx, "Ratio": ratio_name, "Type": "Offline BC", "MeanReward": mean_r})
        else:
            print(f"  Offline BC: Model not found, skipping.")

        # --- 2. Evaluate PPO (Online) Model ---
        if os.path.exists(PPO_MODEL_PATH):
            ckpt = torch.load(PPO_MODEL_PATH, map_location=DEVICE)
            state_dim, action_dim = ckpt["state_dim"], ckpt["action_dim"]
            
            ppo_policy = ActorCritic(state_dim, action_dim).to(DEVICE)
            ppo_policy.actor.load_state_dict(ckpt["state_dict"])
            ppo_policy.eval()
            
            # --- MODIFIED: Pass seed to eval function ---
            mean_r, std_r = evaluate_policy(ppo_policy, ENV_NAME, NUM_EPISODES, run_seed=run_idx)
            print(f"  Online PPO: Avg Reward = {mean_r:.2f} ± {std_r:.2f}")
            # --- MODIFIED: Add Run index to results ---
            results.append({"Run": run_idx, "Ratio": ratio_name, "Type": "Online PPO", "MeanReward": mean_r})
        else:
            print(f"  Online PPO: Model not found, skipping.")

# ---------------- Final Report ----------------
print("\n🎉 --- Experiment Complete --- 🎉")
if results:
    df = pd.DataFrame(results)
    
    # --- MODIFIED: Use pivot_table to aggregate results across runs ---
    pivot_df_mean = df.pivot_table(index="Ratio", columns="Type", values="MeanReward", aggfunc=np.mean)
    pivot_df_std = df.pivot_table(index="Ratio", columns="Type", values="MeanReward", aggfunc=np.std)

    # Reorder rows to match your list
    ratio_order = [f"{int(r*100)}r_{int(s*100)}s" for r,s in RATIOS]
    pivot_df_mean = pivot_df_mean.reindex(ratio_order)
    pivot_df_std = pivot_df_std.reindex(ratio_order)
    
    print("\nFinal Results Summary (Mean Reward across all runs):")
    print(pivot_df_mean.to_string(float_format="%.2f"))
    
    print("\nFinal Results Summary (Std Deviation of Reward across all runs):")
    print(pivot_df_std.to_string(float_format="%.2f"))

    # --- MODIFIED: Plotting with error bars ---
    try:
        ax = pivot_df_mean.plot(
            kind="line",
            marker="o",
            figsize=(12, 7),
            rot=0,
            title="Agent Performance vs. Real/Synthetic Data Ratio (Avg 5 Runs)",
            # --- NEW: Add error bars ---
            yerr=pivot_df_std 
        )
        ax.set_ylabel(f"Mean Episodic Reward (Avg over {NUM_RUNS} runs)")
        ax.set_xlabel("Data Ratio (Real % / Synthetic %)")
        plt.tight_layout()
        plt.savefig("final_experiment_comparison_allofit_seeds.png")
        print(f"\n📈 Saved final comparison plot to 'final_experiment_comparison_allofit_seeds.png'")
    except ImportError:
        print("\nSkipping plot: `pandas` or `matplotlib` not fully available.")
else:
    print("No results were collected. Check model paths.")