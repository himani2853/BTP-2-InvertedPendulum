import pandas as pd
import numpy as np
# from sdv.sequential import PARModel
from deepecho import PARModel
import torch
import os
import joblib

def create_sequential_dataframe(npz_path):
    """
    Loads the flat .npz file and reconstructs a sequential
    DataFrame with episode_id and step_number.
    """
    print(f"Loading data from {npz_path}...")
    npz = np.load(npz_path, allow_pickle=True)
    flat_steps = npz["steps"]
    
    rows = []
    episode_id = 0
    step_number = 0
    
    print("Reconstructing episodes...")
    for (s, a, r, s2, done) in flat_steps:
        # s (state) is 4D, a (action) is 1D, r is 1D, s2 is 4D, done is 1D
        row = [
            episode_id,
            step_number,
            s[0], s[1], s[2], s[3],  # state
            a[0],                   # action
            r,                      # reward
            s2[0], s2[1], s2[2], s2[3], # next_state
            done
        ]
        rows.append(row)
        
        step_number += 1
        if done:
            episode_id += 1
            step_number = 0
            
    columns = [
        'episode_id', 'step_number',
        's_cart_pos', 's_pole_ang', 's_cart_vel', 's_pole_vel',
        'action', 'reward',
        's2_cart_pos', 's2_pole_ang', 's2_cart_vel', 's2_pole_vel',
        'done'
    ]
    
    df = pd.DataFrame(rows, columns=columns)
    print(f"✅ Reconstructed {len(df)} steps into {episode_id} episodes.")
    return df


def normalize(df):
    """Normalize continuous columns for stable PAR training."""
    df = df.copy()
    cont_cols = [
        's_cart_pos', 's_pole_ang', 's_cart_vel', 's_pole_vel',
        'action', 'reward',
        's2_cart_pos', 's2_pole_ang', 's2_cart_vel', 's2_pole_vel'
    ]
    stats = {}
    for col in cont_cols:
        mean, std = df[col].mean(), df[col].std()
        df[col] = (df[col] - mean) / (std + 1e-6)
        stats[col] = (mean, std)
    print("✅ Normalized continuous features (z-score scaling).")
    return df, stats



if __name__ == "__main__":
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"✅ Using device: {device}")

    DATA_FILE = "../data/expert_trajs_500k.npz"
    # MODEL_SAVE_PATH = "../generators/par_model_500k.pkl"
    MODEL_SAVE_PATH = "../generators/par_model_500k_norm.pkl"
    STATS_SAVE_PATH = "../generators/par_model_500k_stats.npz"


    # 1. Load and process the data
    sequential_df = create_sequential_dataframe(DATA_FILE)
    df_norm, stats = normalize(sequential_df)
    
    # Save normalization stats
    np.savez(STATS_SAVE_PATH, **{k: v for k, v in stats.items()})
    print(f"📊 Saved normalization stats to {STATS_SAVE_PATH}")

    # 2. Initialize the PARModel
    model = PARModel(
        epochs=100, # Train for 100 epochs, not 10.
        verbose=True,
        cuda=(device == "mps") # Use MPS if available
    )
    
    # 3. Train the model (Pass data schema to .fit())
    print("🚀 Starting PARModel training...")
    model.fit(
        # data=sequential_df,
        data=df_norm,
        entity_columns=['episode_id'],  # <-- RENAMED from sequence_key
        sequence_index='step_number',
        context_columns=[]              # <-- Add this (for columns that don't change, you have none)
    )
    
    # 4. Save the new sequential generator
    os.makedirs("../generators", exist_ok=True)
    joblib.dump(model, MODEL_SAVE_PATH)
    # model.save(MODEL_SAVE_PATH)
    # print(f"✅ New PARModel saved to {MODEL_SAVE_PATH}")
    print(f"✅ New Norm PARModel saved to {MODEL_SAVE_PATH}")