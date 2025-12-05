# train_transformer_generator.py
# Trains a small conditional autoregressive Transformer on trajectory windows,
# saves a model checkpoint and produces synthetic sample trajectories.
# Edit DATA_PATH to point to your combined dataset (or a specific checkpoint dataset).
import os
import csv
import math
import random
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader, random_split, WeightedRandomSampler

# ---------------- CONFIG ----------------
# Path to your combined dataset (change if needed)
DATA_PATH = "../data/combined_diverse_dataset.npz"   # <-- set the file you want to use
OUT_MODEL_DIR = "../generators/models_transformer_512_8"

SEQ_LEN = 128           # sequence length to train on
# BATCH_SIZE = 64         # can go up to 128 if no memory issues
BATCH_SIZE = 128  
# EMBED_DIM = 256
EMBED_DIM = 512
# NUM_LAYERS = 6
NUM_LAYERS = 8
NUM_HEADS = 4
FF_DIM = 512
DROPOUT = 0.1

# NUM_EPOCHS = 50         # increase for real training
NUM_EPOCHS = 200
LR = 3e-4
if torch.backends.mps.is_available():
    DEVICE = "mps"
elif torch.cuda.is_available():
    DEVICE = "cuda"
else:
    DEVICE = "cpu"

print("✅ Using device:", DEVICE)

os.makedirs(OUT_MODEL_DIR, exist_ok=True)

print("DEVICE:", DEVICE)
print("Loading dataset:", DATA_PATH)

# ---------------- Load dataset ----------------
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

raw = list(np.load(DATA_PATH, allow_pickle=True)["steps"])
print("Raw transitions loaded:", len(raw))

# reconstruct episodes (safe-guard if flattened)
episodes = []
cur = []
for step in raw:
    obs, action, reward, next_obs, done = step
    cur.append((np.array(obs, dtype=np.float32), np.array(action, dtype=np.float32).reshape(-1),
                float(reward), np.array(next_obs, dtype=np.float32), bool(done)))
    if done:
        episodes.append(cur); cur = []
if cur: episodes.append(cur)
print("Reconstructed episodes:", len(episodes))

# extract sliding windows of length SEQ_LEN+1 (we predict shifted targets)
sequences = []
for ep in episodes:
    states = np.vstack([s[0] for s in ep])
    actions = np.vstack([s[1] for s in ep])
    L = states.shape[0]
    if L < SEQ_LEN + 1: continue
    stride = max(1, SEQ_LEN//2)
    for start in range(0, L - SEQ_LEN, stride):
        end = start + SEQ_LEN + 1
        sequences.append((states[start:end], actions[start:end]))
print("Extracted windows:", len(sequences))
if len(sequences) == 0:
    raise RuntimeError("No sequences extracted: check SEQ_LEN and episode lengths.")

# ---------------- Normalization ----------------
all_states = np.vstack([s for seq in sequences for s in seq[0]])
all_actions = np.vstack([a for seq in sequences for a in seq[1]])
state_mean = all_states.mean(axis=0); state_std = all_states.std(axis=0) + 1e-8
action_mean = all_actions.mean(axis=0); action_std = all_actions.std(axis=0) + 1e-8
print("state dim:", state_mean.shape, "action dim:", action_mean.shape)

# ---------------- Dataset ----------------
class TrajDataset(Dataset):
    def __init__(self, sequences, seq_len, s_mean, s_std, a_mean, a_std):
        self.seq_len = seq_len
        self.sequences = sequences
        self.s_mean, self.s_std = s_mean, s_std
        self.a_mean, self.a_std = a_mean, a_std
    def __len__(self): return len(self.sequences)
    def __getitem__(self, idx):
        s, a = self.sequences[idx]
        s_in = s[:self.seq_len]; a_in = a[:self.seq_len]
        s_tgt = s[1:self.seq_len+1]; a_tgt = a[1:self.seq_len+1]
        s_in = (s_in - self.s_mean)/self.s_std; s_tgt = (s_tgt - self.s_mean)/self.s_std
        a_in = (a_in - self.a_mean)/self.a_std; a_tgt = (a_tgt - self.a_mean)/self.a_std
        x_in = np.concatenate([s_in, a_in], axis=-1).astype(np.float32)
        y = np.concatenate([s_tgt, a_tgt], axis=-1).astype(np.float32)
        return x_in, y

dataset = TrajDataset(sequences, SEQ_LEN, state_mean, state_std, action_mean, action_std)

# train/val split
val_frac = 0.1
val_count = max(1, int(len(dataset) * val_frac))
train_count = len(dataset) - val_count
train_ds, val_ds = random_split(dataset, [train_count, val_count])

# --- NEW: Weighted Sampler ---
print("Calculating weights for training set to prioritize rare states...")
train_weights = []
# Get the original indices from the training subset
for idx in train_ds.indices:
    # Get the (states, actions) tuple from the original dataset
    s, a = dataset.sequences[idx]
    
    # Define what is "rare": high pole angle, high velocity, or high action
    is_rare = np.any(np.abs(s[:, 2]) > 0.1) or \
              np.any(np.abs(s[:, 3]) > 1.0) or \
              np.any(np.abs(a) > 1.0)
    
    # Give rare sequences 10x more weight
    train_weights.append(10.0 if is_rare else 1.0)

# Create the sampler
sampler = WeightedRandomSampler(
    weights=train_weights, 
    num_samples=len(train_weights), 
    replacement=True
)

# --- UPDATED: Pass sampler to train_loader ---
# Note: You MUST remove shuffle=True when using a sampler
train_loader = DataLoader(
    train_ds, 
    batch_size=BATCH_SIZE, 
    sampler=sampler, 
    drop_last=True
)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

# train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
# val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

# ---------------- Model ----------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))
    def forward(self, x):
        return x + self.pe[:, :x.size(1)].to(x.device)

class TrajTransformer(nn.Module):
    def __init__(self, input_dim, d_model, nhead, num_layers, dim_feedforward, dropout):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.out = nn.Linear(d_model, input_dim)
    def forward(self, x):
        h = self.input_proj(x)
        h = self.pos(h)
        h = self.transformer(h)
        return self.out(h)

state_dim = sequences[0][0].shape[1]
action_dim = sequences[0][1].shape[1]
input_dim = state_dim + action_dim

model = TrajTransformer(input_dim, EMBED_DIM, NUM_HEADS, NUM_LAYERS, FF_DIM, DROPOUT).to(DEVICE)
mse = nn.MSELoss()
opt = torch.optim.AdamW(model.parameters(), lr=LR)

# ---------------- Training loop ----------------


def train_epoch():
    model.train(); total=0.0; 
    for xb, yb in tqdm(train_loader, desc="Training", leave=False):
        xb = xb.to(DEVICE); yb = yb.to(DEVICE)
        pred = model(xb)
        loss_mse = mse(pred, yb)
        pred_a = pred[..., state_dim:state_dim+action_dim]
        smooth = torch.mean((pred_a[:,1:,:] - pred_a[:,:-1,:])**2)
        # loss = loss_mse + 0.1 * smooth
        loss = loss_mse
        opt.zero_grad(); loss.backward(); opt.step()
        total += loss.item();
    return total / len(train_loader)

def eval_epoch():
    model.eval(); total=0.0; 
    with torch.no_grad():
        for xb, yb in tqdm(val_loader, desc="Validating", leave=False):
            xb = xb.to(DEVICE); yb = yb.to(DEVICE)
            pred = model(xb)
            total += mse(pred, yb).item(); 
    return total / len(val_loader)

print(f"Train size: {len(train_ds)}, Val size: {len(val_ds)}")
log_path = os.path.join(OUT_MODEL_DIR, "training_log.csv")
with open(log_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["epoch", "train_loss", "val_loss", "time_sec"])

checkpoints = [0.3, 0.5, 0.7, 0.9, 1.0]
checkpoint_epochs = [max(1, int(NUM_EPOCHS * p)) for p in checkpoints]
print(f"Checkpoint epochs: {checkpoint_epochs}")

for epoch in range(1, NUM_EPOCHS + 1):
    start = time.time()
    tr = train_epoch()
    va = eval_epoch()
    end = time.time()
    duration = end - start

    # Console summary
    print(f"[Epoch {epoch:03d}/{NUM_EPOCHS}] "
          f"Train Loss: {tr:.6f} | Val Loss: {va:.6f} | "
          f"Time: {duration:.1f}s")

    # --- Append to log file ---
    with open(log_path, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([epoch, tr, va, round(duration, 3)])

    # --- Save checkpoint at milestones ---
    if epoch in checkpoint_epochs:
        pct = int((epoch / NUM_EPOCHS) * 100)
        ckpt_name = f"transformer_generator_{pct}pct.pth"
        ckpt_path = os.path.join(OUT_MODEL_DIR, ckpt_name)
        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "state_mean": state_mean, "state_std": state_std,
            "action_mean": action_mean, "action_std": action_std,
            "train_loss": tr, "val_loss": va,
        }, ckpt_path)
        print(f"💾 Saved checkpoint: {ckpt_path}")

print(f"✅ Training complete. Logs saved to {log_path}")

# for epoch in range(NUM_EPOCHS):
#     start = time.time()
#     tr = train_epoch(); va = eval_epoch()
#     end = time.time()
#     print(f"[Epoch {epoch+1:03d}/{NUM_EPOCHS}] "
#           f"Train Loss: {tr:.6f} | Val Loss: {va:.6f} | "
#           f"Time: {(end-start):.1f}s")

# # save model + normalizers
# save_path = os.path.join(OUT_MODEL_DIR, "transformer_generator.pth")
# torch.save({
#     "model_state": model.state_dict(),
#     "state_mean": state_mean, "state_std": state_std,
#     "action_mean": action_mean, "action_std": action_std,
# }, save_path)
# print("Saved model to", save_path)

# # ---------------- Sampling (autoregressive) ----------------
# model.eval()
# NUM_SAMPLES = 10
# SAMPLE_LEN = 300
# synth_samples = []
# with torch.no_grad():
#     for i in range(NUM_SAMPLES):
#         ep = random.choice(episodes)
#         start = random.randint(0, max(0, len(ep)-2))
#         s0 = np.array(ep[start][0], dtype=np.float32)
#         s_prev = (s0 - state_mean)/state_std
#         a_prev = np.zeros_like(action_mean, dtype=np.float32)
#         traj_s = [s0]; traj_a = []
#         for t in range(SAMPLE_LEN):
#             x_in = np.concatenate([s_prev, (a_prev - action_mean)/action_std], axis=-1).astype(np.float32)
#             seq_in = np.tile(x_in, (SEQ_LEN, 1))[None,...]  # shape (1, seq_len, D)
#             seq_t = torch.from_numpy(seq_in).to(DEVICE)
#             pred = model(seq_t)
#             last = pred[:, -1, :].cpu().numpy()[0]
#             s_pred = last[:state_dim] * state_std + state_mean
#             a_pred = last[state_dim:state_dim+action_dim] * action_std + action_mean
#             traj_s.append(s_pred); traj_a.append(a_pred)
#             s_prev = (s_pred - state_mean) / state_std
#             a_prev = a_pred
#         synth_samples.append((np.stack(traj_s), np.stack(traj_a)))

# np.savez_compressed(OUT_SYNTH_PATH, samples=np.array(synth_samples, dtype=object))
# print("Saved synthetic samples to", OUT_SYNTH_PATH)

# print("Done. For production training: increase NUM_EPOCHS, BATCH_SIZE and use full dataset.")
