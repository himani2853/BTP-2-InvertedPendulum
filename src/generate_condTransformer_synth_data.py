import os
import math
import random
import numpy as np
import torch
from torch import nn
from tqdm import tqdm
import matplotlib.pyplot as plt

# ---------------- CONFIG ----------------
MODEL_PATH = "../generators/models_transformer_512_8/transformer_generator_50pct.pth"
OUT_PATH = "../data/synthetic_samples_transformer_100epoch_512_8.npz"
NUM_SAMPLES = 500     # number of synthetic trajectories to generate
SAMPLE_LEN = 300      # length of each *newly generated* part
SEQ_LEN = 128         # must match training sequence length
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"

# --- NEW: Config for prompting ---
PROMPT_DATA_PATH = "../data/combined_diverse_dataset.npz"
USE_WEIGHTED_PROMPTING = True # Use the same "rare state" logic as training

print(f"✅ Using device: {DEVICE}")
print(f"Loading trained transformer model from: {MODEL_PATH}")

# ---------------- Model Definition (same as training) ----------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))
    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class TrajTransformer(nn.Module):
    def __init__(self, input_dim, d_model=512, nhead=4, num_layers=8, dim_feedforward=512, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos = PositionalEncoding(d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers)
        self.out = nn.Linear(d_model, input_dim)
    def forward(self, x):
        h = self.input_proj(x)
        h = self.pos(h)
        h = self.transformer(h)
        return self.out(h)

# ---------------- Load model and stats ----------------
checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
state_mean, state_std = checkpoint["state_mean"], checkpoint["state_std"]
action_mean, action_std = checkpoint["action_mean"], checkpoint["action_std"]
input_dim = len(state_mean) + len(action_mean)
model = TrajTransformer(input_dim).to(DEVICE)
model.load_state_dict(checkpoint["model_state"])
model.eval()
print("✅ Model and normalization stats loaded.")

# --- NEW: Load Real Data for Prompting ---
print(f"Loading prompt data from: {PROMPT_DATA_PATH}")

raw = list(np.load(PROMPT_DATA_PATH, allow_pickle=True)["steps"])

# Reconstruct episodes
episodes = []
cur = []
for step in raw:
    obs, action, reward, next_obs, done = step
    cur.append((np.array(obs, dtype=np.float32), np.array(action, dtype=np.float32).reshape(-1)))
    if bool(done):
        episodes.append(cur); cur = []
if cur: episodes.append(cur)
print(f"Reconstructed {len(episodes)} episodes.")

# Extract sliding windows (must match training script)
prompt_sequences = []
for ep in episodes:
    states = np.vstack([s[0] for s in ep])
    actions = np.vstack([s[1] for s in ep])
    L = states.shape[0]
    if L < SEQ_LEN + 1: continue
    stride = max(1, SEQ_LEN//2)
    for start in range(0, L - SEQ_LEN, stride):
        end = start + SEQ_LEN + 1
        prompt_sequences.append((states[start:end], actions[start:end]))

print(f"✅ Loaded {len(prompt_sequences)} real prompt sequences.")

# --- NEW: Calculate weights for prompting (copy from training) ---
prompt_weights = []
if USE_WEIGHTED_PROMPTING:
    print("Calculating weights for prompt sequences...")
    for s, a in prompt_sequences:
        # Use the *prompt* part (first SEQ_LEN steps) to check for rarity
        s_prompt = s[:SEQ_LEN]
        a_prompt = a[:SEQ_LEN]
        is_rare = np.any(np.abs(s_prompt[:, 2]) > 0.1) or \
                  np.any(np.abs(s_prompt[:, 3]) > 1.0) or \
                  np.any(np.abs(a_prompt) > 1.0)
        prompt_weights.append(10.0 if is_rare else 1.0)
    print(f"✅ Weights calculated. {sum(prompt_weights)/len(prompt_weights):.2f} avg weight.")

# ---------------- Synthetic Data Generation (Autoregressive with Prompting) ----------------
print(f"Generating {NUM_SAMPLES} synthetic trajectories of length {SAMPLE_LEN}...")

# synth_samples = []
synth_samples_array = np.empty(NUM_SAMPLES, dtype=object)
with torch.no_grad():
    for i in tqdm(range(NUM_SAMPLES), desc="Generating trajectories", dynamic_ncols=True):
        
        # --- MODIFIED: Select a real prompt sequence ---
        if USE_WEIGHTED_PROMPTING:
            s_chunk, a_chunk = random.choices(prompt_sequences, weights=prompt_weights, k=1)[0]
        else:
            s_chunk, a_chunk = random.choice(prompt_sequences)

        # The prompt is the first SEQ_LEN steps
        s_prompt = s_chunk[:SEQ_LEN]
        a_prompt = a_chunk[:SEQ_LEN]

        # --- MODIFIED: Initialize the window with the real, normalized prompt ---
        window = []
        for t in range(SEQ_LEN):
            s_norm = (s_prompt[t] - state_mean) / state_std
            a_norm = (a_prompt[t] - action_mean) / action_std
            window.append(np.concatenate([s_norm, a_norm]))

        # --- MODIFIED: Initialize trajectories with the prompt data ---
        # We will store the *full* trajectory (prompt + generated)
        traj_s = list(s_prompt) 
        traj_a = list(a_prompt)

        # --- UNCHANGED (logic): The autoregressive loop ---
        # This loop now "completes" the prompt
        for t in range(SAMPLE_LEN): # This generates SAMPLE_LEN *new* steps
            seq_in = np.stack(window)[None, ...].astype(np.float32)  # (1, SEQ_LEN, D)
            seq_t = torch.from_numpy(seq_in).to(DEVICE)
            pred = model(seq_t)
            last = pred[:, -1, :].cpu().numpy()[0]

            # decode back to real state/action
            s_pred = last[:len(state_mean)] * state_std + state_mean
            a_pred = last[len(state_mean):] * action_std + action_mean
            
            # --- MODIFIED: Removed the artificial noise line ---
            # sigma = 0.01 
            # a_pred = a_pred + np.random.normal(0, sigma, size=a_pred.shape)

            traj_s.append(s_pred)
            traj_a.append(a_pred)

            # update rolling window
            new_entry = np.concatenate([
                (s_pred - state_mean) / state_std,
                (a_pred - action_mean) / action_std
            ])
            window.pop(0)
            window.append(new_entry)

        # --- MODIFIED: Save the combined (prompt + generated) trajectory ---
        # synth_samples.append((np.stack(traj_s), np.stack(traj_a)))
        synth_samples_array[i] = (np.stack(traj_s), np.stack(traj_a))

print("✅ Generation complete.")
# Save all generated samples
# np.savez_compressed(OUT_PATH, samples=np.array(synth_samples, dtype=object))
np.savez_compressed(OUT_PATH, samples=synth_samples_array)
print(f"✅ Saved synthetic trajectories to: {OUT_PATH}")

# --- MODIFIED: Total transitions now includes the prompt ---
print(f"Total transitions: {NUM_SAMPLES * (SEQ_LEN + SAMPLE_LEN):,}")

# ---------------- Optional sanity visualization ----------------
# --- MODIFIED: This plot now shows the full (prompt+generated) distribution ---
# angles = np.concatenate([s[:, 2] for s, _ in synth_samples])
angles = np.concatenate([s[:, 2] for s, _ in synth_samples_array])
plt.figure(figsize=(6,4))
plt.hist(angles, bins=60, color="orange", alpha=0.7)
plt.title("Synthetic Pole Angle Distribution (Transformer)")
plt.xlabel("Pole Angle θ")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("synthetic_angle_distribution.png")
print("📈 Saved plot: synthetic_angle_distribution.png")

print("Done ✅")