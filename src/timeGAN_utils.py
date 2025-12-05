# timegan_utils.py
# PyTorch implementation of TimeGAN (simplified & MPS-friendly)
# Reference: Yoon et al., TimeGAN (NeurIPS 2019)
# Designed for fixed-length sequences X shape = (N, seq_len, n_features)

import os
import math
import time
import numpy as np
from typing import Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import trange, tqdm

# ----------------------------
# Basic RNN building blocks
# ----------------------------
class RNNEncoder(nn.Module):
    def __init__(self, input_size, hidden_dim, num_layers=1, rnn_type="gru"):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        if rnn_type.lower() == "gru":
            self.rnn = nn.GRU(input_size, hidden_dim, num_layers, batch_first=True)
        else:
            self.rnn = nn.LSTM(input_size, hidden_dim, num_layers, batch_first=True)

    def forward(self, x):
        # x: (B, T, input_size)
        out, h = self.rnn(x)  # out: (B, T, hidden_dim)
        return out


class RNNDecoder(nn.Module):
    def __init__(self, hidden_dim, output_size, num_layers=1, rnn_type="gru"):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        if rnn_type.lower() == "gru":
            self.rnn = nn.GRU(hidden_dim, hidden_dim, num_layers, batch_first=True)
        else:
            self.rnn = nn.LSTM(hidden_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_size)

    def forward(self, h):  # h: (B, T, hidden_dim)
        out, _ = self.rnn(h)
        return self.fc(out)  # (B, T, output_size)

# ----------------------------
# TimeGAN networks
# ----------------------------
class Embedder(nn.Module):
    def __init__(self, n_features, hidden_dim, num_layers=1):
        super().__init__()
        self.rnn = RNNEncoder(n_features, hidden_dim, num_layers)
        self.fc = nn.Linear(hidden_dim, hidden_dim)
        self.act = nn.ReLU()

    def forward(self, x):
        h = self.rnn(x)              # (B, T, hidden_dim)
        z = self.act(self.fc(h))     # (B, T, hidden_dim)
        return z


class Recovery(nn.Module):
    def __init__(self, hidden_dim, n_features, num_layers=1):
        super().__init__()
        self.decoder = RNNDecoder(hidden_dim, n_features, num_layers)

    def forward(self, h):
        x_tilde = self.decoder(h)    # (B, T, n_features)
        return x_tilde


class Generator(nn.Module):
    def __init__(self, noise_dim, hidden_dim, num_layers=1):
        super().__init__()
        self.rnn = RNNEncoder(noise_dim, hidden_dim, num_layers)
        self.fc = nn.Linear(hidden_dim, hidden_dim)
        self.act = nn.ReLU()

    def forward(self, z_noise):
        # z_noise: (B, T, noise_dim)
        h = self.rnn(z_noise)                   # (B, T, hidden_dim)
        g = self.act(self.fc(h))                # (B, T, hidden_dim)
        return g


class Supervisor(nn.Module):
    def __init__(self, hidden_dim, num_layers=1):
        super().__init__()
        # Supervisor predicts next latent from current latent
        self.rnn = RNNEncoder(hidden_dim, hidden_dim, num_layers)
        self.fc = nn.Linear(hidden_dim, hidden_dim)
        self.act = nn.ReLU()

    def forward(self, h):
        s = self.rnn(h)             # (B, T, hidden_dim)
        out = self.act(self.fc(s))  # (B, T, hidden_dim)
        return out


class Discriminator(nn.Module):
    def __init__(self, hidden_dim, num_layers=1):
        super().__init__()
        self.rnn = RNNEncoder(hidden_dim, hidden_dim, num_layers)
        self.fc = nn.Linear(hidden_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, h):
        y = self.rnn(h)          # (B, T, hidden_dim)
        # apply FC to each time step
        y = self.fc(y)           # (B, T, 1)
        return self.sigmoid(y)   # (B, T, 1)


# ----------------------------
# TimeGAN wrapper
# ----------------------------
class TimeGAN:
    def __init__(
        self,
        input_size: int,
        seq_len: int,
        hidden_dim: int = 24,
        noise_dim: int = 24,
        num_layers: int = 1,
        batch_size: int = 128,
        device: Optional[torch.device] = None,
        lr: float = 1e-3,
        verbose: bool = True,
    ):
        """
        input_size : number of features per time step
        seq_len    : fixed sequence length T
        hidden_dim : latent/hidden dimensionality
        noise_dim  : dimension of per-step noise input to generator
        """
        self.input_size = input_size
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.noise_dim = noise_dim
        self.num_layers = num_layers
        self.batch_size = batch_size
        self.lr = lr
        self.verbose = verbose

        self.device = device or (torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu"))
        # Networks
        self.embedder = Embedder(input_size, hidden_dim, num_layers).to(self.device)
        self.recovery = Recovery(hidden_dim, input_size, num_layers).to(self.device)
        self.generator = Generator(noise_dim, hidden_dim, num_layers).to(self.device)
        self.supervisor = Supervisor(hidden_dim, num_layers).to(self.device)
        self.discriminator = Discriminator(hidden_dim, num_layers).to(self.device)

        # Optimizers
        self.opt_embed = optim.Adam(list(self.embedder.parameters()) + list(self.recovery.parameters()), lr=self.lr)
        self.opt_gen = optim.Adam(list(self.generator.parameters()) + list(self.supervisor.parameters()), lr=self.lr)
        self.opt_disc = optim.Adam(self.discriminator.parameters(), lr=self.lr)

        # Loss functions
        self.mse = nn.MSELoss()
        self.bce = nn.BCELoss()

    # ---------- helpers ----------
    def _batchify(self, X):
        # X: np array (N, T, input_size)
        tensor = torch.tensor(X, dtype=torch.float32, device=self.device)
        ds = TensorDataset(tensor)
        return DataLoader(ds, batch_size=self.batch_size, shuffle=True, drop_last=True)

    def _sample_noise(self, batch_size):
        # sample per-step noise: (B, T, noise_dim)
        return torch.randn(batch_size, self.seq_len, self.noise_dim, device=self.device)

    # ---------- training stages ----------
    def pretrain_embedder(self, X, epochs=50):
        """
        Pretrain embedder + recovery as an autoencoder (reconstruction loss).
        """
        loader = self._batchify(X)
        self.embedder.train(); self.recovery.train()
        for epoch in trange(epochs, desc="Pretrain Embedder"):
            epoch_loss = 0.0
            for (xb,) in loader:
                # forward
                h = self.embedder(xb)            # (B, T, H)
                x_tilde = self.recovery(h)       # (B, T, input_size)
                loss = self.mse(x_tilde, xb)
                self.opt_embed.zero_grad()
                loss.backward()
                self.opt_embed.step()
                epoch_loss += loss.item()
            if self.verbose:
                tqdm.write(f"[Embedder] Epoch {epoch+1}/{epochs} loss={epoch_loss/len(loader):.6f}")

    def pretrain_supervisor(self, X, epochs=50):
        """
        Train supervisor to predict next step in latent space (supervised loss).
        """
        loader = self._batchify(X)
        self.embedder.eval(); self.supervisor.train()
        for epoch in trange(epochs, desc="Pretrain Supervisor"):
            epoch_loss = 0.0
            for (xb,) in loader:
                with torch.no_grad():
                    h = self.embedder(xb)  # (B, T, H)
                # supervisor predicts next latent
                s = self.supervisor(h)
                # supervised loss compares s[:, :-1] to h[:, 1:]
                loss_s = self.mse(s[:, :-1, :], h[:, 1:, :])
                self.opt_gen.zero_grad()
                loss_s.backward()
                self.opt_gen.step()
                epoch_loss += loss_s.item()
            if self.verbose:
                tqdm.write(f"[Supervisor] Epoch {epoch+1}/{epochs} loss={epoch_loss/len(loader):.6f}")

    def _discriminator_train_step(self, x_h, x_h_fake):
        """
        Train discriminator to distinguish real latents vs fake latents.
        x_h: real latent h (B, T, H)
        x_h_fake: fake latent from generator+supervisor (B, T, H)
        """
        self.discriminator.train()
        B = x_h.shape[0]
        y_real = torch.ones(B, self.seq_len, 1, device=self.device)
        y_fake = torch.zeros(B, self.seq_len, 1, device=self.device)

        # real scores
        y_hat_real = self.discriminator(x_h)
        loss_real = self.bce(y_hat_real, y_real)

        # fake scores (detach to avoid generator gradients)
        y_hat_fake = self.discriminator(x_h_fake.detach())
        loss_fake = self.bce(y_hat_fake, y_fake)

        loss = loss_real + loss_fake
        self.opt_disc.zero_grad()
        loss.backward()
        self.opt_disc.step()
        return loss.item()

    def _generator_adversarial_loss(self, x_h_fake):
        # generator wants discriminator(x_h_fake) -> ones
        y_hat_fake = self.discriminator(x_h_fake)
        y_real = torch.ones_like(y_hat_fake, device=self.device)
        loss_g = self.bce(y_hat_fake, y_real)
        return loss_g

    def train(
        self,
        X: np.ndarray,
        iters_embed: int = 100,
        iters_supervisor: int = 100,
        iters_joint: int = 1000,
        batch_size: Optional[int] = None,
        print_every: int = 10,
    ):
        """
        Full training pipeline:
         1) pretrain embedder+recovery
         2) pretrain supervisor
         3) joint adversarial training (generator+supervisor vs discriminator) + supervised & reconstruction losses
        X: np.array (N, T, input_size)
        """
        if batch_size is not None:
            self.batch_size = batch_size

        # ensure shape
        assert X.ndim == 3 and X.shape[1] == self.seq_len and X.shape[2] == self.input_size

        # Convert to torch loader
        loader = self._batchify(X)

        # 1) Pretrain embedder+recovery
        if iters_embed > 0:
            self.pretrain_embedder(X, epochs=iters_embed)

        # 2) Pretrain supervisor
        if iters_supervisor > 0:
            self.pretrain_supervisor(X, epochs=iters_supervisor)

        # 3) Joint training
        if self.verbose:
            print("\nStarting joint adversarial training...")

        self.embedder.train(); self.recovery.train()
        self.generator.train(); self.supervisor.train()
        self.discriminator.train()

        total_steps = iters_joint
        step = 0
        pbar = trange(total_steps, desc="Joint training")

        # To speed up, create iterator over loader cycles
        loader_cycle = iter(loader)

        while step < total_steps:
            try:
                (xb,) = next(loader_cycle)
            except StopIteration:
                loader_cycle = iter(loader)
                (xb,) = next(loader_cycle)

            B = xb.size(0)

            # === 1) Generator + Supervisor update ===
            z_noise = self._sample_noise(B)                         # (B, T, noise_dim)
            e_hat = self.generator(z_noise)                         # (B, T, H)
            h_hat = self.supervisor(e_hat)                          # (B, T, H)
            x_hat = self.recovery(h_hat)                            # (B, T, input_size)

            # Autoencoder reconstruction (for stability)
            h = self.embedder(xb)                                   # real latent
            x_tilde = self.recovery(h)

            # Loss components
            #  a) Supervised loss: s[:, :-1] vs h[:, 1:]
            s = self.supervisor(h)
            loss_supervised = self.mse(s[:, :-1, :], h[:, 1:, :])

            #  b) Generator adversarial loss: make discriminator label fake as real
            loss_g_adv = self._generator_adversarial_loss(h_hat)

            #  c) Moment loss: match first & second moments between h and h_hat (optional)
            loss_m1 = torch.mean(torch.abs(torch.mean(h, dim=0) - torch.mean(h_hat, dim=0)))
            loss_m2 = torch.mean(torch.abs(torch.std(h, dim=0) - torch.std(h_hat, dim=0)))

            # d) Reconstruction loss (autoencoder)
            loss_rec = self.mse(x_tilde, xb)

            # total generator loss (weights from paper can be tuned)
            # g_loss = loss_g_adv + 100 * loss_supervised + 10 * (loss_m1 + loss_m2)
            g_loss = loss_g_adv + 200 * loss_supervised + 10 * (loss_m1 + loss_m2) + 100 * loss_rec # <-- Give 2x weight to supervised loss

            self.opt_gen.zero_grad()
            g_loss.backward(retain_graph=True)
            self.opt_gen.step()

            # === 2) Discriminator update ===
            # Prepare latents: real h vs fake h_hat
            with torch.no_grad():
                h = self.embedder(xb)
                # generate fake latents using generator + supervisor (no grads)
                z_noise = self._sample_noise(B)
                e_hat = self.generator(z_noise)
                h_hat = self.supervisor(e_hat)
            d_loss = self._discriminator_train_step(h, h_hat)

            # === 3) Embedder-recovery (autoencoder) fine-tune step (optional) ===
            # Keep embedder+recovery stable with reconstruction objective
            self.opt_embed.zero_grad()
            x_tilde = self.recovery(self.embedder(xb))
            loss_er = self.mse(x_tilde, xb)
            loss_er.backward()
            self.opt_embed.step()

            # Logging
            if step % print_every == 0 and self.verbose:
                tqdm.write(
                    f"[Step {step}] g_adv={loss_g_adv.item():.6f} g_sup={loss_supervised.item():.6f} "
                    f"rec={loss_rec.item():.6f} m1={loss_m1.item():.6f} m2={loss_m2.item():.6f} d_loss={d_loss:.6f}"
                )

            step += 1
            pbar.update(1)
        pbar.close()
        if self.verbose:
            print("Joint training complete.")

    # ---------------------
    # Sampling / utilities
    # ---------------------
    def sample(self, n_sequences: int = 100, random_state: Optional[int] = None):
        """
        Generate synthetic sequences in original feature dimensionality.
        Returns: numpy array shape (n_sequences, seq_len, input_size)
        """
        self.generator.eval(); self.supervisor.eval(); self.recovery.eval()
        if random_state is not None:
            torch.manual_seed(random_state)
            np.random.seed(random_state)

        n_batches = math.ceil(n_sequences / self.batch_size)
        out = []
        for _ in range(n_batches):
            B = min(self.batch_size, n_sequences - len(out) * self.batch_size)
            z_noise = self._sample_noise(B)
            with torch.no_grad():
                e_hat = self.generator(z_noise)      # (B, T, H)
                h_hat = self.supervisor(e_hat)       # (B, T, H)
                x_hat = self.recovery(h_hat)         # (B, T, input_size)
            out.append(x_hat.cpu().numpy())

        out = np.concatenate(out, axis=0)[:n_sequences]
        return out

    # Save / load convenience wrappers (use joblib or torch.save as needed)
    def save(self, path_dir):
        os.makedirs(path_dir, exist_ok=True)
        torch.save(self.embedder.state_dict(), os.path.join(path_dir, "embedder.pt"))
        torch.save(self.recovery.state_dict(), os.path.join(path_dir, "recovery.pt"))
        torch.save(self.generator.state_dict(), os.path.join(path_dir, "generator.pt"))
        torch.save(self.supervisor.state_dict(), os.path.join(path_dir, "supervisor.pt"))
        torch.save(self.discriminator.state_dict(), os.path.join(path_dir, "discriminator.pt"))

    def load(self, path_dir, map_location=None):
        map_location = map_location or self.device
        self.embedder.load_state_dict(torch.load(os.path.join(path_dir, "embedder.pt"), map_location=map_location))
        self.recovery.load_state_dict(torch.load(os.path.join(path_dir, "recovery.pt"), map_location=map_location))
        self.generator.load_state_dict(torch.load(os.path.join(path_dir, "generator.pt"), map_location=map_location))
        self.supervisor.load_state_dict(torch.load(os.path.join(path_dir, "supervisor.pt"), map_location=map_location))
        self.discriminator.load_state_dict(torch.load(os.path.join(path_dir, "discriminator.pt"), map_location=map_location))
