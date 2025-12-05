import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler
import os
from timeGAN_utils import TimeGAN  # ✅ Use your local TimeGAN class
import joblib  # <-- 1. IMPORT JOBLIB

if __name__ == "__main__":
    MODEL_DIR = "../generators/timegan_500k_utilsChanges"  # 🟢 (B) New dir for modified training
    # MODEL_DIR = "../generators/timegan_500k"
    SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")  # <-- 2. Point to new scaler
    SYNTH_SAVE_PATH = "../data/timegan_synthetic_trajs_500k_utilsChanges.npz"
    # SYNTH_SAVE_PATH = "../data/timegan_synthetic_trajs_500k.npz"

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n🚀 Using device: {device}")

    # -----------------------------
    #### 1. Load normalization params
    # 1. 1. Load scaler
    # -----------------------------
    # scaler_data = np.load(SCALER_PATH)
    # scaler = MinMaxScaler(feature_range=(-1, 1))
    # scaler.data_min_ = scaler_data["data_min"]
    # scaler.data_max_ = scaler_data["data_max"]
    # scaler.data_range_ = scaler.data_max_ - scaler.data_min_
    # scaler.scale_ = 2.0 / (scaler.data_range_ + 1e-8)
    # scaler.min_ = -1 - scaler.data_min_ * scaler.scale_

    # print("✅ Loaded normalization parameters.")
    scaler = joblib.load(SCALER_PATH)  # <-- 3. Load the whole object
    print("✅ Loaded scaler.")

    # -----------------------------
    # 2. Reload trained TimeGAN
    # -----------------------------
    print("📦 Loading trained TimeGAN model...")
    
    model = TimeGAN(
    input_size=6,      # Number of features per time step
    seq_len=50,        # Same sequence length used during training
    # hidden_dim=24,     # Must match training
    hidden_dim=64,     # 🟢 MUST MATCH THE SAVED MODEL'S_DIM (64)
    noise_dim=24,      # Must match training
    # num_layers=1,      # Must match training
    num_layers=3,
    batch_size=128,    # Can be arbitrary for inference
    device=device,
    lr=1e-3,
    verbose=False
    )

    # ✅ Step 2: Load model weights
    model.load(path_dir=MODEL_DIR, map_location=device)

    # ✅ Step 3: Move to device and set eval mode
    # Move each submodule to device manually
    for net in [model.embedder, model.recovery, model.generator, model.supervisor, model.discriminator]:
        net.to(device)

    for net in [model.embedder, model.recovery, model.generator, model.supervisor, model.discriminator]:
        net.eval()
    print("✅ Model loaded successfully.")

    # -----------------------------
    # 3. Generate synthetic sequences
    # -----------------------------
    N_SYNTH = 500  # number of synthetic episodes
    print(f"🚀 Generating {N_SYNTH} synthetic trajectories...")
    with torch.no_grad():
        synth_data = model.sample(N_SYNTH)  # shape: (N, seq_len, n_features)

    synth_data = np.array(synth_data)
    synth_data = np.array([scaler.inverse_transform(seq) for seq in synth_data])

    print(f"✅ Generated shape: {synth_data.shape}")

    # -----------------------------
    # 4. Flatten into (s, a, r, s2, done)
    # -----------------------------
    flat = []
    for seq in synth_data:
        # for i in range(len(seq) - 1):
        for i in range(len(seq)):
            # NOTE: assumes data columns = [s(4), a(1), r(1)] from training
            s = seq[i, :4]
            a = seq[i, 4:5]
            r = seq[i, 5]
            if i == len(seq) - 1:
                # This is the LAST step in the sequence
                s2   = s  # No next state, just use current state
                done = 1.0
            else:
                # This is any other step
                s2   = seq[i + 1, :4]  # s2 is the state from the next step
                done = 0.0
            # s2 = seq[i + 1, :4]
            # done = 0 if i < len(seq) - 2 else 1
            flat.append((s, a, r, s2, done))

    flat = np.array(flat, dtype=object)
    os.makedirs("../data", exist_ok=True)
    np.savez_compressed(SYNTH_SAVE_PATH, data=flat)
    print(f"✅ Synthetic trajectories saved to {SYNTH_SAVE_PATH}")
