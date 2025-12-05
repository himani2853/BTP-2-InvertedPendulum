import numpy as np
import os

# ---------------- CONFIG ----------------
REAL_PATH = "../data/combined_diverse_dataset.npz"
SYN_PATH  = "../data/synthetic_samples_transformer_100epoch_512_8.npz"
# OUT_DIR   = "../data/hybrid_sets_100epoch_512_8"
OUT_DIR   = "../data/hybrid_sets_100epoch_512_8_final_seeds"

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
# ---------------- GENERATE HYBRID DATASETS ----------------
NUM_RUNS = 5
print(f"Running {NUM_RUNS} data generation seeds...")

for run_idx in range(NUM_RUNS):
    print(f"\n--- RUN {run_idx+1}/{NUM_RUNS} ---")
    
    # --- NEW: Set a different random seed for each run ---
    # This ensures "run 0" of 50/50 is different from "run 1" of 50/50
    np.random.seed(run_idx) 

    for real_frac, synth_frac in RATIOS:
        REAL_PER = int(real_frac*100)
        SYNTH_PER = int(synth_frac*100)
        print(f"\n🔧 Building hybrid dataset: {REAL_PER}r_{SYNTH_PER}s (Run {run_idx})")

        num_real = int(len(real_steps) * real_frac)
        num_synth = int(len(synth_steps) * synth_frac)

        # ... (your existing np.random.choice logic) ...
        real_indices = np.random.choice(len(real_steps), num_real, replace=False)
        real_subset = [real_steps[i] for i in real_indices]
        synth_indices = np.random.choice(len(synth_steps), num_synth, replace=False)
        synth_subset = [synth_steps[i] for i in synth_indices]

        # ... (your existing concatenation logic with the edge-case fix) ...
        if len(real_subset) == 0:
            combined = np.array(synth_subset, dtype=object)
        elif len(synth_subset) == 0:
            combined = np.array(real_subset, dtype=object)
        else:
            combined = np.concatenate([np.array(real_subset, dtype=object), 
                                       np.array(synth_subset, dtype=object)], axis=0)
        np.random.shuffle(combined)

        # --- MODIFIED: Add run index to the filename ---
        out_path = os.path.join(OUT_DIR, f"hybrid_dataset_{REAL_PER}r_{SYNTH_PER}s_run{run_idx}.npz")
        np.savez_compressed(out_path, steps=combined)

        print(f"✅ Saved: {out_path}")
        print(f"   → Real: {num_real:,}, Synthetic: {num_synth:,}, Total: {len(combined):,}")

print(f"\n🎉 Done! All {NUM_RUNS} runs of hybrid datasets generated and saved to:", OUT_DIR)