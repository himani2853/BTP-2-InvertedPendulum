import gymnasium as gym
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
import os
import math
from torch.distributions.normal import Normal

# ---------------- CONFIG ----------------
RATIOS = [(1.0, 0.0), (0.9, 0.1), (0.7, 0.3), (0.5, 0.5), (0.3, 0.7), (0.1, 0.9), (0.0, 1.0)]
BC_DIR = "../models/bc_offline_100epoch_512_8_final_seeds"
OUT_DIR = "../models/ppo_online_100epoch_512_8_final_seeds"
ENV_NAME = "InvertedPendulum-v5"

# --- NEW: Add NUM_RUNS ---
NUM_RUNS = 5

DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
print(f"✅ Using device: {DEVICE}")

os.makedirs(OUT_DIR, exist_ok=True)

# ---------------- FIXED: Stochastic ActorCritic ----------------
class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        # Actor network
        self.actor_mean = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, action_dim)
        )
        # We need a learnable standard deviation for PPO
        self.actor_log_std = nn.Parameter(torch.full((1, action_dim), -3.0))

        # Critic network
        self.critic = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 1)
        )
    
    def get_policy(self, state):
        # Returns a probability distribution
        action_mean = self.actor_mean(state)
        action_std = torch.exp(self.actor_log_std.expand_as(action_mean))
        action_std = torch.clamp(action_std, min=1e-3, max=5.0)
        policy = Normal(action_mean, action_std)
        return policy

    def act(self, state):
        # Sample an action for rollouts
        policy = self.get_policy(state)
        action = policy.sample()
        log_prob = policy.log_prob(action).sum(dim=-1)
        value = self.critic(state)
        return action, value, log_prob

    def get_value_and_log_prob(self, state, action):
        # Get value and log_prob for PPO update
        policy = self.get_policy(state)
        log_prob = policy.log_prob(action).sum(dim=-1)
        value = self.critic(state)
        return value, log_prob

# ---------------- PPO GAE Helper ----------------
def compute_advantages(rewards, values, dones, gamma=0.99, lam=0.95):
    adv = np.zeros_like(rewards)
    lastgaelam = 0
    for t in reversed(range(len(rewards))):
        nextnonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * values[t+1] * nextnonterminal - values[t]
        adv[t] = lastgaelam = delta + gamma * lam * nextnonterminal * lastgaelam
    return adv

# ---------------- PPO Hyperparameters ----------------
gamma = 0.99
clip_eps = 0.2
lam = 0.95
epochs = 10
# steps_per_rollout = 2048
steps_per_rollout = 512
max_train_iters = 100 # Increase this for better convergence
# lr = 3e-4
lr = 1e-4

env = gym.make(ENV_NAME)

# ---------------- Main Loop ----------------
# --- NEW: Outer loop for each run ---
for run_idx in range(NUM_RUNS):
    print(f"\n--- STARTING RUN {run_idx+1}/{NUM_RUNS} ---")
    
    # --- NEW: Set seeds for reproducible PPO training ---
    torch.manual_seed(run_idx)
    np.random.seed(run_idx)

    for real_frac, synth_frac in RATIOS:
        REAL_PER = int(real_frac * 100)
        SYNTH_PER = int(synth_frac * 100)
        ratio_name = f"{REAL_PER}r_{SYNTH_PER}s"
        
        # --- MODIFIED: Update print statement ---
        print(f"\n--- Training Online PPO Model: {ratio_name} (Run {run_idx}) ---")
        
        # --- MODIFIED: Add run_idx to filenames ---
        INIT_BC_PATH = f"{BC_DIR}/bc_policy_{ratio_name}_run{run_idx}.pth"
        OUT_MODEL_PATH = f"{OUT_DIR}/ppo_finetuned_{ratio_name}_run{run_idx}.pth"

        if not os.path.exists(INIT_BC_PATH):
            print(f"⚠️ BC weights not found, skipping: {INIT_BC_PATH}")
            continue

        # ---------------- Load pretrained BC ----------------
        ckpt = torch.load(INIT_BC_PATH, map_location=DEVICE)
        state_dim, action_dim = ckpt["state_dim"], ckpt["action_dim"]
        
        policy = ActorCritic(state_dim, action_dim).to(DEVICE)
        # Load BC weights into the *actor_mean* part of the new network
        policy.actor_mean.load_state_dict(ckpt["state_dict"])
        print(f"✅ Loaded BC weights into PPO actor_mean from {INIT_BC_PATH}")

        optimizer = torch.optim.Adam(policy.parameters(), lr=lr)

        # ---------------- PPO Rollout + Update ----------------
        for iteration in tqdm(range(max_train_iters), desc=f"PPO Training ({ratio_name}, Run {run_idx})", dynamic_ncols=True):
            policy.train()
            obs_buf, act_buf, rew_buf, val_buf, logp_buf, done_buf = [], [], [], [], [], []
            
            # --- NEW: Seed the env reset for this rollout ---
            obs, _ = env.reset(seed=run_idx * 100 + iteration) # Unique seed per iteration
            
            for step in range(steps_per_rollout):
                state = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(DEVICE)
                
                with torch.no_grad():
                    action, value, log_prob = policy.act(state)
                
                action_np = action.squeeze(0).cpu().numpy()
                next_obs, reward, terminated, truncated, _ = env.step(action_np)
                done = terminated or truncated
                
                obs_buf.append(obs); act_buf.append(action.cpu().numpy()) # Store action
                rew_buf.append(reward); val_buf.append(value.item()); 
                logp_buf.append(log_prob.item()); done_buf.append(done)
                
                obs = next_obs
                if done: 
                    # --- NEW: Seed the env reset ---
                    obs, _ = env.reset(seed=run_idx * 100 + iteration + step + 1)
            
            with torch.no_grad():
                last_val = policy.critic(torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(DEVICE)).item()
            val_buf.append(last_val)

            adv = compute_advantages(np.array(rew_buf), np.array(val_buf), np.array(done_buf), gamma, lam)
            ret = adv + np.array(val_buf[:-1])

            obs_t = torch.tensor(np.array(obs_buf), dtype=torch.float32).to(DEVICE)
            act_t = torch.tensor(np.array(act_buf), dtype=torch.float32).to(DEVICE)
            adv_t = torch.tensor(adv, dtype=torch.float32).to(DEVICE)
            ret_t = torch.tensor(ret, dtype=torch.float32).to(DEVICE)
            logp_t = torch.tensor(np.array(logp_buf), dtype=torch.float32).to(DEVICE)
            
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

            # --- FIXED: PPO Update Epochs ---
            for _ in range(epochs):
                value_pred, new_log_prob = policy.get_value_and_log_prob(obs_t, act_t)
                
                # Critic loss
                value_loss = F.mse_loss(value_pred.squeeze(), ret_t)
                
                # Actor loss (PPO-Clip)
                ratio = torch.exp(new_log_prob - logp_t)
                clip_adv = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv_t
                policy_loss = -torch.min(ratio * adv_t, clip_adv).mean()
                
                # Total loss
                loss = policy_loss + 0.5 * value_loss
                
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                optimizer.step()
            
        # --- CRITICAL FIX: Save model in standardized format ---
        # We save the *actor_mean* weights so evaluate_agents.py can load them
        torch.save({
            "state_dict": policy.actor_mean.state_dict(), 
            "state_dim": state_dim,
            "action_dim": action_dim
        }, OUT_MODEL_PATH)
        print(f"✅ PPO fine-tuned actor policy saved to {OUT_MODEL_PATH}")

print(f"\n🎉 All {NUM_RUNS} runs of online PPO models trained.")