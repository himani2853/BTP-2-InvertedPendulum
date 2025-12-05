import torch
import gymnasium as gym
import numpy as np
from train_hybrid_bc import BCNet
from tqdm import tqdm
import time
import os
import pandas as pd

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"\n🚀 Using device: {device}")
env = gym.make("InvertedPendulum-v5", render_mode=None)
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]

print("\n🎯 Evaluating BC models for different real/synthetic ratios...\n")
results = []
seeds =[42, 43, 44, 45, 46]
for ratio in [0.0, 0.1, 0.2, 0.25, 0.3, 0.5, 0.6, 0.75, 0.8, 0.9, 1.0]:
# for ratio in [0.0, 0.25, 0.5, 0.75, 0.9, 1.0]:
    model = BCNet(state_dim, action_dim).to(device)
    # model = BCNet(state_dim * 2, action_dim).to(device)
    # model.load_state_dict(torch.load(f"../agents/bc_ratio_{ratio}.pt", map_location=device))
    # model.load_state_dict(torch.load(f"../agents/par_bc_ratio_{ratio}_best.pt", map_location=device))
    model.load_state_dict(torch.load(f"../agents/par_bc_ratio_{ratio}_best_norm.pt", map_location=device))
    model.eval()

    all_rewards = []

    for seed in seeds:
        env.reset(seed=seed)
        rewards = []
        for ep in tqdm(range(20), desc=f"Ratio {ratio:.2f} | Seed {seed}"):
            obs, _ = env.reset(seed=seed + ep)
            # prev_obs = obs.copy()
            total_r = 0.0
            done = False
            while not done:
                # state_input = np.concatenate([prev_obs, obs])
                obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device)
                # obs_tensor = torch.tensor(state_input, dtype=torch.float32, device=device)
                with torch.no_grad():
                    action = model(obs_tensor.unsqueeze(0)).cpu().numpy().flatten()
                # prev_obs = obs.copy()
                obs, r, term, trunc, info = env.step(action)
                total_r += r
                done = term or trunc
            rewards.append(total_r)
        all_rewards.append(np.mean(rewards))

    mean_r = np.mean(all_rewards)
    std_r = np.std(all_rewards)
    print(f"✅ Ratio={ratio:.2f}: mean={mean_r:.2f} ± {std_r:.2f}")
    results.append((ratio, mean_r, std_r))


os.makedirs("../results", exist_ok=True)
df = pd.DataFrame(results, columns=["ratio", "mean_reward", "std_reward"])
# df.to_csv("../results/eval_results.csv", index=False)
# np.savez("../results/eval_results.npz", ratio=df["ratio"].values, mean_reward=df["mean_reward"].values, std_reward=df["std_reward"].values)
# print("💾 Saved evaluation results to ../results/eval_results.csv and .npz")
# df.to_csv("../results/eval_results_best.csv", index=False)
# np.savez("../results/eval_results_best.npz", ratio=df["ratio"].values, mean_reward=df["mean_reward"].values, std_reward=df["std_reward"].values)
# # print("💾 Saved evaluation results to ../results/eval_results_best.csv and .npz")
# df.to_csv("../results/par_eval_results_best.csv", index=False)
# np.savez("../results/par_eval_results_best.npz", ratio=df["ratio"].values, mean_reward=df["mean_reward"].values, std_reward=df["std_reward"].values)
# print("💾 Saved evaluation results to ../results/par_eval_results_best.csv and .npz")
# print("💾 Saved evaluation results to ../results/eval_results_best.csv and .npz")
df.to_csv("../results/par_eval_results_best_norm.csv", index=False)
np.savez("../results/par_eval_results_best_norm.npz", ratio=df["ratio"].values, mean_reward=df["mean_reward"].values, std_reward=df["std_reward"].values)
print("💾 Saved evaluation results to ../results/par_eval_results_best_norm.csv and .npz")