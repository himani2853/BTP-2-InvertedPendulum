import os
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ---------------- CONFIG ----------------
# Ratios to generate (Real%, Synthetic%)
RATIOS = [(1.0, 0.0), (0.9, 0.1), (0.7, 0.3), (0.5, 0.5), (0.3, 0.7), (0.1, 0.9), (0.0, 1.0)]
DATA_DIR = "../data/hybrid_sets_100epoch_512_8_final_seeds"
OUT_DIR = "../models/bc_offline_100epoch_512_8_final_seeds"

# --- NEW: Add NUM_RUNS ---
NUM_RUNS = 5 
EPOCHS = 100
BATCH_SIZE = 256
LR = 3e-4
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
print(f"✅ Using device: {DEVICE}")

os.makedirs(OUT_DIR, exist_ok=True)

# ---------------- Policy Network (Actor) ----------------
class PolicyNet(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, action_dim)
        )
    def forward(self, x): return self.net(x)

# ---------------- Dataset ----------------
class BCDataset(Dataset):
    def __init__(self, steps):
        self.obs = np.stack([s[0] for s in steps]).astype(np.float32)
        self.acts = np.stack([s[1] for s in steps]).astype(np.float32)
    def __len__(self): return len(self.obs)
    def __getitem__(self, idx): return self.obs[idx], self.acts[idx]

# ---------------- Main Loop ----------------
# --- NEW: Outer loop for each run ---
for run_idx in range(NUM_RUNS):
    print(f"\n--- STARTING RUN {run_idx+1}/{NUM_RUNS} ---")
    
    # --- NEW: Set seed for reproducible training ---
    torch.manual_seed(run_idx)
    np.random.seed(run_idx) # For data loader shuffling

    for real_frac, synth_frac in RATIOS:
        REAL_PER = int(real_frac * 100)
        SYNTH_PER = int(synth_frac * 100)
        
        # --- MODIFIED: Update print statement ---
        print(f"\n--- Training Offline BC Model: {REAL_PER}r_{SYNTH_PER}s (Run {run_idx}) ---")
        
        # --- MODIFIED: Add run_idx to filenames ---
        DATA_PATH = f"{DATA_DIR}/hybrid_dataset_{REAL_PER}r_{SYNTH_PER}s_run{run_idx}.npz"
        OUT_MODEL_PATH = f"{OUT_DIR}/bc_policy_{REAL_PER}r_{SYNTH_PER}s_run{run_idx}.pth"

        if not os.path.exists(DATA_PATH):
            print(f"⚠️ Dataset not found, skipping: {DATA_PATH}")
            continue

        data = np.load(DATA_PATH, allow_pickle=True)["steps"]
        dataset = BCDataset(data)
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
        
        state_dim = dataset.obs.shape[1]
        action_dim = dataset.acts.shape[1]

        policy = PolicyNet(state_dim, action_dim).to(DEVICE)
        opt = torch.optim.Adam(policy.parameters(), lr=LR)
        mse = nn.MSELoss()

        for epoch in range(EPOCHS):
            policy.train()
            total_loss = 0.0
            # Use tqdm for inner loop as well
            for obs, act in tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS}", leave=False, dynamic_ncols=True):
                obs, act = obs.to(DEVICE), act.to(DEVICE)
                pred = policy(obs)
                loss = mse(pred, act)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total_loss += loss.item()
            
            # if (epoch + 1) % 20 == 0 or epoch == 0:
            print(f"  [Epoch {epoch+1}] Loss: {total_loss / len(loader):.6f}")

        # Save the standardized dictionary
        torch.save({
            "state_dict": policy.net.state_dict(), # Save actor weights
            "state_dim": state_dim,
            "action_dim": action_dim
        }, OUT_MODEL_PATH)
        print(f"✅ Saved BC policy to {OUT_MODEL_PATH}")

print(f"\n🎉 All {NUM_RUNS} runs of offline BC models trained.")