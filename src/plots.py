import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# print("📂 Loading results from ../results/eval_results.csv")
# print("📂 Loading results from ../results/eval_results_best.csv")
# print("📂 Loading results from ../results/par_eval_results_best.csv")
print("📂 Loading results from ../results/par_eval_results_best_norm.csv")

# Load results safely and cast to float
# df = pd.read_csv("../results/eval_results.csv")
# df = pd.read_csv("../results/eval_results_best.csv")
df = pd.read_csv("../results/par_eval_results_best_norm.csv")
df["ratio"] = df["ratio"].astype(float)
df["mean_reward"] = df["mean_reward"].astype(float)
if "std_reward" in df.columns:
    df["std_reward"] = df["std_reward"].astype(float)
else:
    df["std_reward"] = 0.0

# ✅ Plot mean ± std as error bars
plt.figure(figsize=(7,5))
plt.errorbar(df["ratio"], df["mean_reward"], yerr=df["std_reward"],
             fmt='-o', capsize=5, elinewidth=2, markeredgewidth=2,
             linewidth=2,
             color='royalblue', ecolor='gray', alpha=0.9)

plt.title("Hybrid BC Performance: Real vs. Synthetic Data Ratio", fontsize=13)
plt.xlabel("Ratio of Real Data Used", fontsize=12)
plt.ylabel("Mean Reward over 20 Episodes × 5 Seeds", fontsize=12)
# plt.grid(True, linestyle='--', alpha=0.6)
plt.xticks(df["ratio"])

# Annotate mean values
for x, y, e in zip(df["ratio"], df["mean_reward"], df["std_reward"]):
    plt.text(x, y + e + 0.5, f"{y:.1f}±{e:.1f}", ha='center', fontsize=10)

plt.tight_layout()
os.makedirs("../results", exist_ok=True)
# plt.savefig("../results/eval_plot.png", dpi=300)
# plt.savefig("../results/eval_plot_best.png", dpi=300)
# plt.savefig("../results/par_eval_plot_best.png", dpi=300)
plt.savefig("../results/par_eval_plot_best_norm.png", dpi=300)
# plt.show()

# print("✅ Plot saved to ../results/eval_plot.png")
# print("✅ Plot saved to ../results/eval_plot_best.png")
# print("✅ Plot saved to ../results/par_eval_plot_best.png")
print("✅ Plot saved to ../results/par_eval_plot_best_norm.png")