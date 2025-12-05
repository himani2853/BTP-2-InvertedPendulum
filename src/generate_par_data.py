import pandas as pd
import numpy as np
import joblib  # <-- 1. Use joblib to load
import torch
import os

if __name__ == "__main__":
    MODEL_PATH = "../generators/par_model_500k_norm.pkl"
    SYNTH_SAVE_PATH = "../data/par_synthetic_trajs_500k_norm.npz"
    NUM_EPISODES_TO_GENERATE = 500 # Match the real data
    STATS_PATH = "../generators/par_model_500k_stats.npz"

    print(f"Loading PARModel from {MODEL_PATH}...")
    # --- 2. Use joblib.load() ---
    model = joblib.load(MODEL_PATH)

    print(f"Generating {NUM_EPISODES_TO_GENERATE} synthetic episodes...")
    # --- 3. Use 'num_entities' to sample ---
    synthetic_df = model.sample(num_entities=NUM_EPISODES_TO_GENERATE)

    # Re-order columns to match the format 'train_hybrid_bc.py' expects
    # (s, a, r, s2, done)
    columns_ordered = [
        's_cart_pos', 's_pole_ang', 's_cart_vel', 's_pole_vel',
        'action', 'reward',
        's2_cart_pos', 's2_pole_ang', 's2_cart_vel', 's2_pole_vel',
        'done'
    ]
    synthetic_df = synthetic_df[columns_ordered]

    # 🔁 Denormalize if stats exist
    if os.path.exists(STATS_PATH):
        stats = np.load(STATS_PATH)
        for col in stats.files:
            mean, std = stats[col]
            synthetic_df[col] = synthetic_df[col] * std + mean
        print("✅ Denormalized synthetic data using saved statistics.")
    else:
        print("⚠️ No normalization stats found — saving raw normalized data.")

    # ✂️ Clip extreme values
    synthetic_df = synthetic_df.clip(lower=-3.0, upper=3.0)

    # 🔍 Sanity check
    print("\nPreview of synthetic samples:")
    print(synthetic_df.head())
    print(f"Shape: {synthetic_df.shape}, Columns: {list(synthetic_df.columns)}")

    # Convert to a flat numpy array
    synthetic_np = synthetic_df.to_numpy()

    # Save in the same format as your other files
    os.makedirs("../data", exist_ok=True)
    # Note: we save it as 'data' inside the npz for train_hybrid_bc.py
    np.savez_compressed(SYNTH_SAVE_PATH, data=synthetic_np)

    print(f"✅ Saved synthetic data to {SYNTH_SAVE_PATH}")
    print(f"Data shape: {synthetic_np.shape}")