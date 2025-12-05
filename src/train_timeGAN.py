import numpy as np
import torch
import os
from sklearn.preprocessing import MinMaxScaler
from timeGAN_utils import TimeGAN  # ✅ Use your local implementation
import joblib  # <-- 1. IMPORT JOBLIB

if __name__ == "__main__":
    # -------------------------
    # 1. Load dataset
    # -------------------------
    DATA_PATH = "../data/expert_trajs_500k.npz"
    # SAVE_DIR = "../generators/timegan_500k"
    SAVE_DIR = "../generators/timegan_500k_utilsChanges"  # 🟢 (B) New dir for modified training
    os.makedirs(SAVE_DIR, exist_ok=True)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"🚀 Using device: {device}")

    npz = np.load(DATA_PATH, allow_pickle=True)
    steps = npz["steps"]

    # -------------------------
    # 2. Split into episodes
    # -------------------------
    episodes = []
    current = []
    for (s, a, r, s2, done) in steps:
        current.append(np.concatenate([s, a, [r]]))  # Combine state, action, reward
        if done:
            if len(current) > 5:  # ignore very short episodes
                episodes.append(np.array(current))
            current = []

    print(f"✅ Prepared {len(episodes)} episodes.")

    # -------------------------
    # 3. Normalize per feature
    # -------------------------
    all_data = np.vstack(episodes)
    scaler = MinMaxScaler(feature_range=(-1, 1))
    scaler.fit(all_data)
    episodes = [scaler.transform(ep) for ep in episodes]

    # Save scaler params for later inverse transform
    # np.savez(
    #     os.path.join(SAVE_DIR, "scaler_params.npz"),
    #     data_min=scaler.data_min_,
    #     data_max=scaler.data_max_,
    # )

    # ✅ 2. Save the whole scaler object
    scaler_path = os.path.join(SAVE_DIR, "scaler.pkl")
    joblib.dump(scaler, scaler_path)

    # -------------------------
    # 4. Pad / truncate to fixed length
    # -------------------------
    seq_len = 50  # adjust based on typical episode length
    n_features = episodes[0].shape[1]
    padded = []
    for ep in episodes:
        if len(ep) < seq_len:
            pad = np.repeat(ep[-1:], seq_len - len(ep), axis=0)
            padded.append(np.vstack([ep, pad]))
        else:
            padded.append(ep[:seq_len])

    X = np.stack(padded)
    print(f"📊 Final training tensor shape: {X.shape}")  # (N, T, n_features)
    # 🟢 (A) Add slight noise regularization
    noise = np.random.normal(0, 0.01, X.shape)
    X_train = X + noise
    # -------------------------
    # 5. Initialize & train TimeGAN
    # -------------------------
    model = TimeGAN(
        input_size=n_features,
        seq_len=seq_len,
        # hidden_dim=24,
        hidden_dim=64,  # 🟢 (A) Increased hidden_dim
        noise_dim=24,
        # num_layers=1,  # 1–2 layers often sufficient
        num_layers=3,
        batch_size=128,
        lr=1e-3,
        device=device,
        verbose=True,
    )

    # Multi-stage training
    # model.train(
    #     X_train,                # 🟢 (A) Train on noisy data
    #     iters_embed=1000,       # 🟢 (A) Increased pre-training
    #     iters_supervisor=1000,  # 🟢 (A) Increased pre-training
    #     iters_joint=10000,      # 🟢 (A) Massively increased joint training
    #     print_every=50
    # )
    model.train(
        X_train,
        iters_embed=5000,       # 5x pretraining
        iters_supervisor=5000,  # 5x pretraining
        iters_joint=50000,      # 2.5x joint training
        print_every=100
     )

    # -------------------------
    # 6. Save model
    # -------------------------
    model.save(SAVE_DIR)
    print(f"✅ TimeGAN model saved under {SAVE_DIR}")
