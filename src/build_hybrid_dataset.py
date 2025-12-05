import numpy as np
import os

# ---------------- CONFIG ----------------
REAL_PATH = "../data/combined_diverse_dataset.npz"
SYN_PATH  = "../data/synthetic_samples_transformer_100epoch_512_8.npz"
# OUT_DIR   = "../data/hybrid_sets_100epoch_512_8"
OUT_DIR   = "../data/hybrid_sets_100epoch_512_8_final"

# Ratios to generate (Real%, Synthetic%)
# RATIOS = [(0.9, 0.1), (0.7, 0.3), (0.5, 0.5), (0.3, 0.7), (0.1, 0.9)]
RATIOS = [(1.0, 0.0), (0.9, 0.1), (0.7, 0.3), (0.5, 0.5), (0.3, 0.7), (0.1, 0.9), (0.0, 1.0)]
# RATIOS = [(1.0, 0.0), (0.0, 1.0)]

os.makedirs(OUT_DIR, exist_ok=True)

# ---------------- LOAD DATA ----------------
print("Loading datasets...")
real_data = np.load(REAL_PATH, allow_pickle=True)
synth_data = np.load(SYN_PATH, allow_pickle=True)

real_steps = list(real_data["steps"])  # (obs, action, reward, next_obs, done)
synth_trajs = list(synth_data["samples"])  # list of (states, actions)
synth_steps = []
for s, a in synth_trajs:
    for t in range(len(s)-1):
        synth_steps.append((s[t], a[t], 0.0, s[t+1], False))

print(f"✅ Loaded Real transitions: {len(real_steps):,}")
print(f"✅ Loaded Synthetic transitions: {len(synth_steps):,}")

# ---------------- GENERATE HYBRID DATASETS ----------------
for real_frac, synth_frac in RATIOS:
    print(f"\n🔧 Building hybrid dataset: {int(real_frac*100)}r_{int(synth_frac*100)}s")

    num_real = int(len(real_steps) * real_frac)
    num_synth = int(len(synth_steps) * synth_frac)

    # 1. Pick random indices
    real_indices = np.random.choice(len(real_steps), num_real, replace=False)
    # 2. Slice the array using those indices
    real_subset = [real_steps[i] for i in real_indices]
    synth_indices = np.random.choice(len(synth_steps), num_synth, replace=False)
    synth_subset = [synth_steps[i] for i in synth_indices]

    # Convert both to arrays before concatenating to ensure consistency
    # combined = np.concatenate([np.array(real_subset, dtype=object), 
    #                            np.array(synth_subset, dtype=object)], axis=0)
    # np.random.shuffle(combined)
    if len(real_subset) == 0:
        # We only have synthetic data
        combined = np.array(synth_subset, dtype=object)
    elif len(synth_subset) == 0:
        # We only have real data
        combined = np.array(real_subset, dtype=object)
    else:
        # We have both, concatenate them
        combined = np.concatenate([np.array(real_subset, dtype=object), 
                                   np.array(synth_subset, dtype=object)], axis=0)
    
    # Shuffle the final combined array
    np.random.shuffle(combined)

    out_path = os.path.join(OUT_DIR, f"hybrid_dataset_{int(real_frac*100)}r_{int(synth_frac*100)}s.npz")
    np.savez_compressed(out_path, steps=combined)

    print(f"✅ Saved: {out_path}")
    print(f"   → Real: {num_real:,}, Synthetic: {num_synth:,}, Total: {len(combined):,}")

print("\n🎉 Done! All hybrid datasets generated and saved to:", OUT_DIR)
