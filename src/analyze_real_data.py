import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import gaussian_kde
import pandas as pd

# ----------------------------
# Load data
# ----------------------------
data = np.load("../data/combined_diverse_dataset.npz", allow_pickle=True)["steps"]
# data = np.load("../data/expert_trajs_500k.npz", allow_pickle=True)["steps"]
print(f"Total transitions: {len(data):,}")
print("Example step tuple: (obs, action, reward, next_obs, done)")
print(data[0])

# ----------------------------
# Basic arrays
# ----------------------------
states = np.array([s[0] for s in data])  # shape (N, 4)
actions = np.array([s[1] for s in data]).reshape(-1, 1)
rewards = np.array([s[2] for s in data])

# Gym InvertedPendulum state structure:
# [cart_pos, cart_vel, pole_angle, pole_ang_vel]
x, x_dot, theta, theta_dot = states[:, 0], states[:, 1], states[:, 2], states[:, 3]

# ----------------------------
# 1️⃣ Reward statistics
# ----------------------------
print("\n--- Reward statistics ---")
print("Mean reward per step:", np.mean(rewards))
print("Std dev reward per step:", np.std(rewards))
print("Min / Max reward:", np.min(rewards), np.max(rewards))

plt.figure(figsize=(6,4))
plt.hist(rewards, bins=50, color="skyblue", edgecolor="black")
plt.title("Reward Distribution per Step")
plt.xlabel("Reward"); plt.ylabel("Frequency")
plt.grid(alpha=0.3)
plt.tight_layout()
# plt.savefig("reward_distribution_baseline.png")
plt.savefig("reward_distribution_diverse.png")
# plt.show()

# ----------------------------
# 2️⃣ State distributions
# ----------------------------
fig, axs = plt.subplots(2, 2, figsize=(10, 8))
axs = axs.ravel()
names = ["Cart Position (x)", "Cart Velocity (ẋ)", "Pole Angle (θ)", "Pole Angular Velocity (θ̇)"]
for i, (arr, name) in enumerate(zip(states.T, names)):
    sns.histplot(arr, bins=60, kde=True, ax=axs[i], color="lightcoral")
    axs[i].set_title(name)
    axs[i].set_xlabel("Value")
    axs[i].set_ylabel("Count")
plt.suptitle("Marginal Distributions of States", fontsize=14)
plt.tight_layout()
# plt.savefig("state_distributions_baseline.png")
plt.savefig("state_distributions_diverse.png")
# plt.show()

# ----------------------------
# 3️⃣ Phase plot (θ vs θ̇)
# ----------------------------
plt.figure(figsize=(6,6))
plt.scatter(theta, theta_dot, s=1, alpha=0.3)
plt.title("Phase Plot: Pole Angle vs Angular Velocity")
plt.xlabel("Pole Angle (θ)")
plt.ylabel("Pole Angular Velocity (θ̇)")
plt.grid(alpha=0.3)
plt.tight_layout()
# plt.savefig("phase_plot_theta_thetaDot_baseline.png")
plt.savefig("phase_plot_theta_thetaDot_diverse.png")
# plt.show()

# ----------------------------
# 4️⃣ Action distribution
# ----------------------------
plt.figure(figsize=(6,4))
sns.histplot(actions.flatten(), bins=60, kde=True, color="mediumseagreen")
plt.title("Distribution of Actions Taken by Expert")
plt.xlabel("Action Value")
plt.ylabel("Frequency")
plt.grid(alpha=0.3)
plt.tight_layout()
# plt.savefig("action_distribution_baseline.png")
plt.savefig("action_distribution_diverse.png")
# plt.show()

# ----------------------------
# 5️⃣ 2D joint plots for correlations
# ----------------------------
sns.jointplot(x=theta, y=theta_dot, kind="kde", fill=True, cmap="coolwarm")
plt.suptitle("KDE Joint Distribution: θ vs θ̇", y=1.02, fontsize=13)
plt.savefig("joint_kde_theta_thetaDot_diverse.png")
# plt.savefig("joint_kde_theta_thetaDot_baseline.png")
# plt.show()

sns.jointplot(x=x, y=theta, kind="hex", cmap="viridis")
plt.suptitle("Cart Position vs Pole Angle", y=1.02, fontsize=13)
plt.savefig("cart_position_vs_pole_angle_diverse.png")
# plt.savefig("cart_position_vs_pole_angle_baseline.png")
# plt.show()

# ----------------------------
# 6️⃣ Pairwise correlations
# ----------------------------
df = pd.DataFrame(states, columns=["x", "x_dot", "theta", "theta_dot"])
corr = df.corr()
plt.figure(figsize=(5,4))
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Between State Variables")
plt.tight_layout()
plt.savefig("state_correlation_heatmap_diverse.png")
# plt.savefig("state_correlation_heatmap_baseline.png")
# plt.show()

# ----------------------------
# 7️⃣ Smoothness / temporal stability
# ----------------------------
# Approximate "jerkiness" of control = |Δaction|
delta_a = np.abs(np.diff(actions.flatten()))
plt.figure(figsize=(6,4))
plt.plot(delta_a[:1000])
plt.title("Control Smoothness (|Δaction| over first 1000 steps)")
plt.xlabel("Time step")
plt.ylabel("|Δaction|")
plt.tight_layout()
plt.savefig("control_smoothness_diverse.png")
# plt.savefig("control_smoothness_baseline.png")
# plt.show()

print("\n--- Summary ---")
print(f"Mean |Δaction|: {np.mean(delta_a):.6f}")
print(f"Std |Δaction|: {np.std(delta_a):.6f}")
print("Interpretation:")
print("  • Low mean (<0.01): expert actions are smooth and stable.")
print("  • High mean (>0.05): policy produces jerky control (noisy).")
