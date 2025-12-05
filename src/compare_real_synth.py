"""
compare_real_synth.py
Compares real/diverse dataset with synthetic transformer-generated trajectories.
Generates side-by-side plots and computes statistical similarity metrics.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from scipy.stats import entropy, wasserstein_distance

# ---------------- CONFIG ----------------
REAL_PATH = "../data/combined_diverse_dataset.npz"
# SYNTH_PATH = "../data/synthetic_samples_transformer_100epochs.npz"
SYNTH_PATH = "../data/synthetic_samples_transformer_100epoch_512_8.npz"
OUT_DIR = "../analysis_outputs"
sns.set(style="whitegrid", font_scale=1.1)

import os
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------- Load datasets ----------------
print("Loading datasets...")
real_steps = np.load(REAL_PATH, allow_pickle=True)["steps"]
synth_samples = np.load(SYNTH_PATH, allow_pickle=True)["samples"]

print(f"✅ Loaded real data: {len(real_steps):,} transitions")
print(f"✅ Loaded synthetic data: {len(synth_samples):,} trajectories")

# Convert synthetic data into (state, action) arrays
synth_states = np.concatenate([s[0] for s in synth_samples])
synth_actions = np.concatenate([s[1] for s in synth_samples])

# Convert real data into (state, action)
real_states = np.array([s[0] for s in real_steps])
real_actions = np.array([s[1] for s in real_steps]).reshape(-1, 1)

# Extract components
x_r, xdot_r, theta_r, thetadot_r = real_states.T
x_s, xdot_s, theta_s, thetadot_s = synth_states.T

# ---------------- 1️⃣ Compare distributions ----------------
features = [
    ("Cart Position (x)", x_r, x_s),
    ("Cart Velocity (ẋ)", xdot_r, xdot_s),
    ("Pole Angle (θ)", theta_r, theta_s),
    ("Pole Angular Velocity (θ̇)", thetadot_r, thetadot_s),
    ("Action", real_actions.flatten(), synth_actions.flatten())
]

print("\nComputing distribution similarity (KL + Wasserstein)...")
kl_results, w_results = {}, {}

for name, real_f, synth_f in features:
    # histogram-based KL divergence
    hist_r, bins = np.histogram(real_f, bins=80, density=True)
    hist_s, _ = np.histogram(synth_f, bins=bins, density=True)
    hist_r += 1e-10; hist_s += 1e-10
    kl = entropy(hist_r, hist_s)
    w = wasserstein_distance(real_f, synth_f)
    kl_results[name] = kl
    w_results[name] = w

    # Plot overlays
    plt.figure(figsize=(6,4))
    sns.kdeplot(real_f, label="Real", color="blue", fill=True, alpha=0.4)
    sns.kdeplot(synth_f, label="Synthetic", color="orange", fill=True, alpha=0.4)
    plt.title(f"{name} Distribution Comparison")
    plt.xlabel(name)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/{name.replace(' ', '_')}_dist_compare.png")
    plt.close()

print("✅ Saved feature distribution plots.\n")

# ---------------- 2️⃣ Correlation comparison ----------------
df_real = pd.DataFrame(real_states, columns=["x", "x_dot", "theta", "theta_dot"])
df_synth = pd.DataFrame(synth_states, columns=["x", "x_dot", "theta", "theta_dot"])

corr_real = df_real.corr()
corr_synth = df_synth.corr()

fig, axs = plt.subplots(1, 2, figsize=(10,4))
sns.heatmap(corr_real, annot=True, cmap="coolwarm", fmt=".2f", ax=axs[0])
axs[0].set_title("Real State Correlation")
sns.heatmap(corr_synth, annot=True, cmap="coolwarm", fmt=".2f", ax=axs[1])
axs[1].set_title("Synthetic State Correlation")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/correlation_compare.png")
plt.close()

# ---------------- 3️⃣ Print summary metrics ----------------
print("📊 KL Divergence (lower is better):")
for k,v in kl_results.items():
    print(f"  {k:25s}: {v:.5f}")

print("\n📏 Wasserstein Distance (lower is better):")
for k,v in w_results.items():
    print(f"  {k:25s}: {v:.5f}")

# ---------------- 4️⃣ Phase-space comparison ----------------
plt.figure(figsize=(6, 6))
try:
    sns.kdeplot(x=theta_r, y=thetadot_r, fill=True, cmap="Blues", levels=30, alpha=0.6, label="Real")
    sns.kdeplot(x=theta_s, y=thetadot_s, fill=True, cmap="Oranges", levels=30, alpha=0.4, label="Synthetic")
except ValueError as e:
    print("⚠️ KDE failed (probably uniform data) — using scatter fallback.")
    plt.scatter(theta_r, thetadot_r, s=1, alpha=0.3, c="blue", label="Real")
    plt.scatter(theta_s, thetadot_s, s=1, alpha=0.3, c="orange", label="Synthetic")

plt.title("θ vs θ̇ (Phase Space: Real vs Synthetic)")
plt.xlabel("Pole Angle (θ)")
plt.ylabel("Pole Angular Velocity (θ̇)")
plt.legend()
plt.tight_layout()
plt.savefig("../analysis_outputs/phase_comparison_theta_thetaDot.png")
