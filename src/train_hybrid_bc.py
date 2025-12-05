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

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"\n🚀 Using device: {device}\n")

def load_data(ratio_real=0.5):
    real = np.load("../data/expert_trajs_500k.npz", allow_pickle=True)["steps"]
    # synth = np.load("../data/par_synthetic_trajs_500k.npz", allow_pickle=True)["data"]
    synth = np.load("../data/par_synthetic_trajs_500k_norm.npz", allow_pickle=True)["data"]
    
    # real = np.load("../data/expert_trajs.npz", allow_pickle=True)["steps"]
    # synth = np.load("../data/synthetic_trajs.npz", allow_pickle=True)["data"]

    # Real data
    real_X = np.array([s for s, a, r, s2, d in real])
    # real_X = np.array([np.concatenate([s, s2]) for s, a, r, s2, d in real])
    real_y = np.array([a for s, a, r, s2, d in real])
    print("Real data range:", np.min(real_X), np.max(real_X))
    print("Real data range:", np.min(real_y), np.max(real_y))
    
    
    
    # Synthetic data
    synth = np.array(synth, dtype=np.float32)
    synth_X = synth[:, [0,1,2,3]]
    # synth_X = synth[:, [0,1,2,3,6,7,8,9]]   # s and s2
    synth_y = synth[:, [4]]                 # a
    print("Synthetic data range:", np.min(synth_X), np.max(synth_X))
    print("Synthetic data range:", np.min(synth_y), np.max(synth_y))
    synth_X = np.clip(synth_X, np.min(real_X), np.max(real_X))
    for i in range(4):  # first 4 state dims
        plt.figure(figsize=(8,4))
        sns.kdeplot(real_X[:, i], label=f"Real s[{i}]", fill=True)
        sns.kdeplot(synth_X[:, i], label=f"Synth s[{i}]", fill=True)
        plt.legend()
        plt.title(f"Real vs Synthetic for state[{i}]")
        # plt.show()
        plt.savefig(f"../results/real_vs_synth_state_{i}_par.png", dpi=300)

    # Clip synthetic actions to be in the same range as real actions
    if len(real_y) > 0:
        synth_y = np.clip(synth_y, np.min(real_y), np.max(real_y))
    print("Synthetic data range_clip:", np.min(synth_y), np.max(synth_y))
    for i in range(4):  # first 4 state dims
        sns.kdeplot(real_y[:, 0], label="Real action", fill=True)
        sns.kdeplot(synth_y[:, 0], label="Synthetic action", fill=True)
        plt.legend()
        plt.title("Action distribution")
        # plt.show()
        plt.savefig(f"../results/real_vs_synth_action_{i}_par.png", dpi=300)

    TOTAL_SIZE = len(real_X) # Fix total size to the real dataset size
    n_real = int(TOTAL_SIZE * ratio_real)
    n_synth = TOTAL_SIZE - n_real

    # def rescale(x):
    #     real_min = np.min(real_X)
    #     real_max = np.max(real_X)
    #     return 2 * (x - real_min) / (real_max - real_min) - 1  # scale to [-1, 1]

    # real_X = rescale(real_X)
    # synth_X = rescale(synth_X)
    # X = np.vstack([real_X[:n_real], synth_X[:n_synth]])
    # y = np.vstack([real_y[:n_real], synth_y[:n_synth]])

    # Get random indices for sampling
    real_indices = np.random.permutation(len(real_X))
    synth_indices = np.random.permutation(len(synth_X))

    # Handle 0% and 100% cases
    if n_real == 0:
        X = synth_X[synth_indices[:n_synth]]
        y = synth_y[synth_indices[:n_synth]]
    elif n_synth == 0:
        X = real_X[real_indices[:n_real]]
        y = real_y[real_indices[:n_real]]
    else:
        # Stack random samples
        X = np.vstack([real_X[real_indices[:n_real]], 
                       synth_X[synth_indices[:n_synth]]])
        y = np.vstack([real_y[real_indices[:n_real]], 
                       synth_y[synth_indices[:n_synth]]])
        
        # Shuffle the final combined dataset
        shuffle_indices = np.random.permutation(len(X))
        X = X[shuffle_indices]
        y = y[shuffle_indices]

    return X, y


# class BCNet(nn.Module):
#     def __init__(self, input_dim, output_dim):
#         super().__init__()
#         self.net = nn.Sequential(
#             nn.Linear(input_dim, 128),
#             nn.ReLU(),
#             nn.Linear(128, 64),
#             nn.ReLU(),
#             nn.Linear(64, output_dim)
#         )

#     def forward(self, x):
#         return self.net(x)


# Example BCNet architecture
class BCNet(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.l1 = nn.Linear(state_dim, 256)
        self.l2 = nn.Linear(256, 256)
        self.l3 = nn.Linear(256, action_dim)
        self.dropout = nn.Dropout(p=0.3)  # <-- Add this

    def forward(self, x):
        x = F.relu(self.l1(x))
        x = self.dropout(x)  # <-- Add this
        x = F.relu(self.l2(x))
        x = self.dropout(x)  # <-- Add this
        x = self.l3(x)
        return x


def train_bc_best(ratio_real=0.5, epochs=100):
    start_total = time.time()
    X, y = load_data(ratio_real)
    exit(0)
    if X is None: # Check if data loading failed
        return
    # Split and move to device
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.1)
    X_train = torch.tensor(X_train, dtype=torch.float32, device=device)
    y_train = torch.tensor(y_train, dtype=torch.float32, device=device)
    X_val = torch.tensor(X_val, dtype=torch.float32, device=device)
    y_val = torch.tensor(y_val, dtype=torch.float32, device=device)

    # Model, optimizer, loss
    model = BCNet(X.shape[1], y.shape[1]).to(device)
    opt = optim.Adam(model.parameters(), lr=1e-3)
    # optimizer = torch.optim.Adam(
    #     model.parameters(), 
    #     lr=1e-3, 
    #     weight_decay=1e-5  # <-- Add this
    # )
    loss_fn = nn.MSELoss()

    print(f"\n🚀 Training BC model | ratio_real={ratio_real:.2f} | epochs={epochs}")
    best_val_loss = float("inf")
    best_epoch = -1
    # best_path = f"../agents/bc_ratio_{ratio_real}_best.pt"
    # best_path = f"../agents/par_bc_ratio_{ratio_real}_best.pt"
    best_path = f"../agents/par_bc_ratio_{ratio_real}_best_norm.pt"

    for epoch in tqdm(range(epochs), desc=f"Ratio {ratio_real:.2f}"):
        epoch_start = time.time()
        model.train()

        # Training step
        opt.zero_grad()
        preds = model(X_train)
        loss = loss_fn(preds, y_train)
        loss.backward()
        opt.step()

        # Validation step
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(X_val), y_val).item()

        # Log progress
        tqdm.write(
            f"Epoch {epoch+1:02d} | train={loss.item():.4f}, val={val_loss:.4f} | "
            f"time={time.time()-epoch_start:.2f}s"
        )

        # ✅ Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            torch.save(model.state_dict(), best_path)
            tqdm.write(f"💾 New best model saved at epoch {best_epoch} (val_loss={best_val_loss:.4f})")

    total_time = time.time() - start_total
    print(f"✅ Best val_loss={best_val_loss:.4f} (epoch {best_epoch}) | total time={total_time:.1f}s")
    print(f"📁 Saved best model to: {best_path}")


if __name__ == "__main__":
    for ratio in [0.0, 0.1, 0.2, 0.25, 0.3, 0.5, 0.6, 0.75, 0.8, 0.9, 1.0]:
        # train_bc(ratio_real=ratio)
        train_bc_best(ratio_real=ratio, epochs=100)
