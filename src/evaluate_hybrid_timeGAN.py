import torch
import gymnasium as gym
import numpy as np
import pandas as pd
from tqdm import tqdm
import os
import time

from train_hybrid_timeGAN import BCNet  # Make sure this matches your new BC script

# =====================================================
# Device setup
# =====================================================
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"\n🚀 Using device: {device}\n")

# =====================================================
# Environment setup
# =====================================================
env = gym.make("InvertedPendulum-v5", render_mode=None)
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]

print("\n🎯 Evaluating BC models trained on Real + TimeGAN Synthetic Data\n")

# =====================================================
# Evaluation parameters
# =====================================================
seeds = [42, 43, 44, 45, 46]
ratios = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
results = []

# =====================================================
# Evaluation loop
# =====================================================
for ratio in ratios:
    # model_path = f"../agents/timegan_bc_ratio_{ratio:.2f}_best.pt"
    model_path = f"../agents/timegan_bc_ratio_{ratio:.2f}_best_utilsChanges.pt"
    if not os.path.exists(model_path):
        print(f"⚠️ Model not found for ratio {ratio:.2f}, skipping...")
        continue

    # Load trained BC model
    model = BCNet(state_dim, action_dim).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    all_rewards = []

    for seed in seeds:
        env.reset(seed=seed)
        rewards = []
        ep_lengths = [] # 🟢 (D) Add list for lengths

        for ep in tqdm(range(20), desc=f"Ratio {ratio:.2f} | Seed {seed}"):
            obs, _ = env.reset(seed=seed + ep)
            done = False
            total_reward = 0.0
            ep_length = 0  # <-- FIX 1: Initialize length counter here

            while not done:
                ep_length += 1  # <-- FIX 2: Increment step counter
                obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device)
                with torch.no_grad():
                    action = model(obs_tensor.unsqueeze(0)).cpu().numpy().flatten()
                obs, r, term, trunc, info = env.step(action)
                total_reward += r
                done = term or trunc

            rewards.append(total_reward)
            ep_lengths.append(ep_length)  # <-- FIX 3: Append the correct value

        all_rewards.append(np.mean(rewards))

    mean_r = np.mean(all_rewards)
    std_r = np.std(all_rewards)
    # print(f"✅ Ratio={ratio:.2f}: Mean Reward = {mean_r:.2f} ± {std_r:.2f}")
    mean_len = np.mean(ep_lengths) # 🟢 (D) Calculate mean length

    # results.append((ratio, mean_r, std_r))
    print(f"✅ Ratio={ratio:.2f}: Mean Reward = {mean_r:.2f} ± {std_r:.2f} | Mean Length = {mean_len:.1f}")

    results.append((ratio, mean_r, std_r, mean_len))

# =====================================================
# Save results
# =====================================================
os.makedirs("../results", exist_ok=True)
# df = pd.DataFrame(results, columns=["ratio", "mean_reward", "std_reward"])
df = pd.DataFrame(results, columns=["ratio", "mean_reward", "std_reward", "mean_length"])

# save_csv = "../results/timegan_eval_results.csv"
# save_npz = "../results/timegan_eval_results.npz"
save_csv = "../results/timegan_eval_results_utilsChanges.csv"
save_npz = "../results/timegan_eval_results_utilsChanges.npz"

df.to_csv(save_csv, index=False)
# np.savez(save_npz, ratio=df["ratio"].values, mean_reward=df["mean_reward"].values, std_reward=df["std_reward"].values)
np.savez(save_npz, ratio=df["ratio"].values, mean_reward=df["mean_reward"].values, std_reward=df["std_reward"].values, mean_length=df["mean_length"].values)
print(f"\n💾 Saved evaluation results to:")
print(f"   • CSV : {save_csv}")
print(f"   • NPZ : {save_npz}")
