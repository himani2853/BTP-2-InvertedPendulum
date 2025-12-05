import gymnasium as gym
from stable_baselines3 import PPO
import numpy as np
import os
from sklearn.decomposition import PCA

# ==========================================================
# Config
# ==========================================================
EXPERT_PATH = "../experts/ppo_invertedpendulum_500k"
SAVE_DIR = "../data/diverse_trajs/"
NUM_EPISODES = 300       # per condition
NOISE_LEVELS = [0.00, 0.05, 0.10, 0.15]  # increasing diversity
PERTURB_INIT = True      # randomize initial state slightly

os.makedirs(SAVE_DIR, exist_ok=True)

# ==========================================================
# Helper functions
# ==========================================================
def collect_trajectories(model, env, num_episodes=200, noise_std=0.0, perturb_init=True):
    trajectories = []
    for ep in range(num_episodes):
        obs, _ = env.reset()

        # Perturb initial conditions (angle, angular velocity)
        if perturb_init:
            delta = np.array([
                np.random.uniform(-0.05, 0.05),  # cart pos
                np.random.uniform(-0.02, 0.02),  # cart vel
                np.random.uniform(-0.15, 0.15),  # pole angle
                np.random.uniform(-0.10, 0.10)   # pole ang vel
            ])
            obs = obs + delta

        done = False
        episode = []
        while not done:
            action, _ = model.predict(obs, deterministic=False)
            if noise_std > 0:
                action += np.random.normal(0, noise_std, size=action.shape)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode.append((obs, action, reward, next_obs, done))
            obs = next_obs
        trajectories.append(episode)
    return trajectories


def flatten_trajectories(trajectories):
    flat = []
    for ep in trajectories:
        flat.extend(ep)
    return flat


def compute_diversity_metrics(flat_data):
    states = np.vstack([s[0] for s in flat_data])
    theta = states[:, 2]
    theta_dot = states[:, 3]

    theta_std = np.std(theta)
    theta_dot_std = np.std(theta_dot)

    pca = PCA(n_components=4)
    pca.fit(states)
    pca_var = pca.explained_variance_ratio_[0]

    short_episodes = sum([len(ep) < 900 for ep in trajectories])
    short_frac = short_episodes / len(trajectories)

    return dict(
        theta_std=theta_std,
        theta_dot_std=theta_dot_std,
        pca_first_var=pca_var,
        short_frac=short_frac
    )


# ==========================================================
# Main
# ==========================================================
if __name__ == "__main__":
    env = gym.make("InvertedPendulum-v5", render_mode=None)
    model = PPO.load(EXPERT_PATH)
    print(f"✅ Loaded expert model from: {EXPERT_PATH}")

    all_metrics = []

    for noise_std in NOISE_LEVELS:
        print(f"\n=== Collecting trajectories: noise_std={noise_std:.2f} ===")
        trajectories = collect_trajectories(model, env,
                                            num_episodes=NUM_EPISODES,
                                            noise_std=noise_std,
                                            perturb_init=PERTURB_INIT)
        flat = flatten_trajectories(trajectories)
        fname = f"trajs_noise{int(noise_std*100):02d}.npz"
        np.savez_compressed(os.path.join(SAVE_DIR, fname),
                            steps=np.array(flat, dtype=object))
        print(f"💾 Saved {len(flat):,} transitions to {fname}")

        # Compute diversity metrics
        metrics = compute_diversity_metrics(flat)
        metrics["noise_std"] = noise_std
        all_metrics.append(metrics)
        print(f"📊 Diversity metrics:")
        for k, v in metrics.items():
            if k != "noise_std":
                print(f"  {k}: {v:.4f}")

    # Save all diversity metrics
    np.savez(os.path.join(SAVE_DIR, "diversity_metrics.npz"),
             results=np.array(all_metrics, dtype=object))
    print("\n✅ All diversity datasets and metrics saved in", SAVE_DIR)

    print("\nSummary Table:")
    for m in all_metrics:
        print(f"noise={m['noise_std']:.2f} | θ_std={m['theta_std']:.4f} | θ̇_std={m['theta_dot_std']:.4f} | PCA1={m['pca_first_var']:.3f} | short_ep_frac={m['short_frac']:.3f}")
