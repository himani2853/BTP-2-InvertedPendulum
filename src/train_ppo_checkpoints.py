import gymnasium as gym
from stable_baselines3 import PPO
import torch
import os

if __name__ == "__main__":
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print("✅ Using device:", device)

    # ----------------------------------------------------------
    # Environment and model setup
    # ----------------------------------------------------------
    env = gym.make("InvertedPendulum-v5", render_mode=None)
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        clip_range=0.2,
        policy_kwargs=dict(net_arch=[128, 128]),
        device=device
    )

    # ----------------------------------------------------------
    # Training schedule
    # ----------------------------------------------------------
    TOTAL_TIMESTEPS = 500_000
    CHECKPOINTS = [50_000, 100_000, 200_000, 300_000, 400_000, 500_000]
    SAVE_DIR = "../experts"
    os.makedirs(SAVE_DIR, exist_ok=True)

    # ----------------------------------------------------------
    # Incremental training with checkpoint saves
    # ----------------------------------------------------------
    timesteps_trained = 0
    for next_target in CHECKPOINTS:
        # Train only the remaining amount to reach this checkpoint
        steps_to_train = next_target - timesteps_trained
        print(f"\n🚀 Training from {timesteps_trained} → {next_target} steps...")
        model.learn(total_timesteps=steps_to_train, reset_num_timesteps=False)
        timesteps_trained = next_target

        # Save checkpoint
        ckpt_path = os.path.join(SAVE_DIR, f"ppo_invertedpendulum_{next_target//1000}k")
        model.save(ckpt_path)
        print(f"💾 Saved checkpoint at {ckpt_path}")

    print(f"\n✅ Training completed ({TOTAL_TIMESTEPS:,} total timesteps)")
    print(f"Checkpoints saved under {SAVE_DIR}")
