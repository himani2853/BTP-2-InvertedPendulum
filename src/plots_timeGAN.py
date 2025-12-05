import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# =====================================================
# Load evaluation results
# =====================================================
# results_path = "../results/timegan_eval_results.csv"
results_path = "../results/timegan_eval_results_utilsChanges.csv"
print(f"📂 Loading results from {results_path}")

df = pd.read_csv(results_path)
df["ratio"] = df["ratio"].astype(float)
df["mean_reward"] = df["mean_reward"].astype(float)
df["std_reward"] = df.get("std_reward", 0.0).astype(float)

# =====================================================
# Plot setup
# =====================================================
plt.figure(figsize=(7, 5))
plt.errorbar(
    df["ratio"],
    df["mean_reward"],
    yerr=df["std_reward"],
    fmt="-o",
    capsize=5,
    elinewidth=2,
    markeredgewidth=2,
    linewidth=2,
    color="royalblue",
    ecolor="gray",
    alpha=0.9,
)

plt.title("Hybrid BC with TimeGAN Synthetic Data", fontsize=13)
plt.xlabel("Ratio of Real Data Used", fontsize=12)
plt.ylabel("Mean Reward (20 Episodes × 5 Seeds)", fontsize=12)
plt.xticks(df["ratio"])
plt.grid(True, linestyle="--", alpha=0.5)

# Annotate values
for x, y, e in zip(df["ratio"], df["mean_reward"], df["std_reward"]):
    plt.text(x, y + e + 0.5, f"{y:.1f}±{e:.1f}", ha="center", fontsize=9)

plt.tight_layout()
os.makedirs("../results", exist_ok=True)
# plot_path = "../results/timegan_eval_plot.png"
plot_path = "../results/timegan_eval_plot_utilsChanges.png"
plt.savefig(plot_path, dpi=300)
print(f"✅ Plot saved to {plot_path}")
