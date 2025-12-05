import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
import time
import torch.nn.functional as F
import os

# =====================================================
# Device Setup
# =====================================================
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"\n🚀 Using device: {device}\n")

# =====================================================
# 1️⃣ Data Loading and Visualization
# =====================================================
def load_data(ratio_real=0.5):
    """Load expert (real) and TimeGAN-generated (synthetic) data."""
    real = np.load("../data/expert_trajs_500k.npz", allow_pickle=True)["steps"]
    real_X = np.array([s for s, a, r, s2, d in real])
    real_y = np.array([a for s, a, r, s2, d in real])
    print(f"📈 Real data loaded: {real_X.shape[0]} samples")
    
    # Synthetic data
    # synth = np.load("../data/timegan_synthetic_trajs_500k.npz", allow_pickle=True)["data"]
    synth = np.load("../data/timegan_synthetic_trajs_500k_utilsChanges.npz", allow_pickle=True)["data"]
    synth = [tuple(item) for item in synth]  # ensure tuples
    synth_X = np.array([s for s, a, r, s2, d in synth])
    synth_y = np.array([a for s, a, r, s2, d in synth])

    print(f"🧠 Synthetic data loaded: {synth_X.shape[0]} samples")

    # Clip and align ranges
    synth_X = np.clip(synth_X, np.min(real_X), np.max(real_X))
    synth_y = np.clip(synth_y, np.min(real_y), np.max(real_y))
    print(f"✅ Real: X={real_X.shape}, y={real_y.shape}")
    print(f"✅ Synth: X={synth_X.shape}, y={synth_y.shape}")

    # Visualization for sanity check
    os.makedirs("../results", exist_ok=True)
    for i in range(4):
        plt.figure(figsize=(8, 4))
        sns.kdeplot(real_X[:, i], label=f"Real s[{i}]", fill=True)
        sns.kdeplot(synth_X[:, i], label=f"Synth s[{i}]", fill=True)
        plt.legend()
        plt.title(f"Real vs Synthetic state[{i}]")
        plt.savefig(f"../results/timegan_state_{i}_dist.png", dpi=300)
        plt.close()

    plt.figure(figsize=(8, 4))
    sns.kdeplot(real_y[:, 0], label="Real action", fill=True)
    sns.kdeplot(synth_y[:, 0], label="Synthetic action", fill=True)
    plt.legend()
    plt.title("Real vs Synthetic Action Distribution")
    plt.savefig("../results/timegan_action_dist.png", dpi=300)
    plt.close()

    # Combine datasets
    total_size = len(real_X)
    n_real = int(total_size * ratio_real)
    n_synth = total_size - n_real

    real_idx = np.random.permutation(len(real_X))
    synth_idx = np.random.permutation(len(synth_X))

    if n_real == 0:
        X, y = synth_X[synth_idx[:n_synth]], synth_y[synth_idx[:n_synth]]
    elif n_synth == 0:
        X, y = real_X[real_idx[:n_real]], real_y[real_idx[:n_real]]
    else:
        X = np.vstack([real_X[real_idx[:n_real]], synth_X[synth_idx[:n_synth]]])
        y = np.vstack([real_y[real_idx[:n_real]], synth_y[synth_idx[:n_synth]]])
        shuffle_idx = np.random.permutation(len(X))
        X, y = X[shuffle_idx], y[shuffle_idx]

    print(f"✅ Combined dataset: {len(X)} | Real={n_real} | Synth={n_synth}")
    return X, y


# =====================================================
# 2️⃣ BC Network
# =====================================================
class BCNet(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        # self.fc1 = nn.Linear(state_dim, 256)
        # self.fc2 = nn.Linear(256, 256)
        # self.fc3 = nn.Linear(256, action_dim)
        self.net = nn.Sequential(
                nn.Linear(state_dim, 256),
                nn.LayerNorm(256),  # 🟢 (C) Add LayerNorm
                nn.Tanh(),          # 🟢 (C) Switch to Tanh
                nn.Dropout(p=0.3),
                nn.Linear(256, 256),
                nn.LayerNorm(256),  # 🟢 (C) Add LayerNorm
                nn.Tanh(),          # 🟢 (C) Switch to Tanh
                nn.Dropout(p=0.3),
                nn.Linear(256, action_dim)
        )
        self.dropout = nn.Dropout(p=0.3)

    def forward(self, x):
        # x = F.relu(self.fc1(x))
        # x = self.dropout(x)
        # x = F.relu(self.fc2(x))
        # x = self.dropout(x)
        # x = self.fc3(x)
        # return x
        return self.net(x)



# =====================================================
# 3️⃣ Training
# =====================================================
def train_bc_timegan(ratio_real=0.5, epochs=100):
    start = time.time()
    X, y = load_data(ratio_real)
    if X is None:
        return

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.1)
    X_train = torch.tensor(X_train, dtype=torch.float32, device=device)
    y_train = torch.tensor(y_train, dtype=torch.float32, device=device)
    X_val = torch.tensor(X_val, dtype=torch.float32, device=device)
    y_val = torch.tensor(y_val, dtype=torch.float32, device=device)

    model = BCNet(X.shape[1], y.shape[1]).to(device)
    # optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5) # 🟢 (C) Smaller LR
    loss_fn = nn.MSELoss()

    best_loss, best_epoch = float("inf"), -1
    os.makedirs("../agents", exist_ok=True)
    model_path = f"../agents/timegan_bc_ratio_{ratio_real:.2f}_best_utilsChanges.pt"
    # model_path = f"../agents/timegan_bc_ratio_{ratio_real:.2f}_best.pt"

    print(f"\n🚀 Training BC | ratio_real={ratio_real:.2f} | epochs={epochs}")
    for epoch in tqdm(range(epochs), desc=f"Ratio {ratio_real:.2f}"):
        model.train()
        optimizer.zero_grad()
        loss = loss_fn(model(X_train), y_train)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(X_val), y_val).item()

        tqdm.write(f"Epoch {epoch+1:03d} | Train={loss.item():.4f} | Val={val_loss:.4f}")

        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch + 1
            torch.save(model.state_dict(), model_path)
            tqdm.write(f"💾 Best model saved (epoch {best_epoch}, val={best_loss:.4f})")

    print(f"\n✅ Done | Best={best_loss:.4f} | Epoch={best_epoch} | Time={time.time()-start:.1f}s")
    print(f"📁 Saved to: {model_path}")


# =====================================================
# 4️⃣ Main
# =====================================================
if __name__ == "__main__":
    # for ratio in [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]:
    #     train_bc_timegan(ratio_real=ratio, epochs=100)
    for ratio in [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]: # Your plot used these
        train_bc_timegan(ratio_real=ratio, epochs=200) # 🟢 (C) More epochs
