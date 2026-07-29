import os, sys, json, math, pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch, torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.policies import ActorCriticPolicy

sys.path.append(os.path.join(_PROJ_ROOT, "env"))
from envs.swmm_rl_env import SWMMLSTMEnv

script_dir = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.abspath(os.path.join(script_dir, "..", "..", ".."))

RAINFALL_CSV = os.path.join(_PROJ_ROOT, "data", "unified_precipitation.csv")
RBC_JSON     = os.path.join(_PROJ_ROOT, "data", "rbc_baselines.json")
STORM_CSV    = os.path.join(_PROJ_ROOT, "data", "150_storms_evaluation_final.csv")
BC_MODEL_PATH = os.path.join(_PROJ_ROOT, "models", "bc_ftt", "bc_ftt.pkl")

OUT_DIR       = os.path.join(_PROJ_ROOT, "models", "ppo_per_storm")
os.makedirs(OUT_DIR, exist_ok=True)

EPISODES_PER_STORM  = 20
STEPS_PER_EPISODE   = 287
TIMESTEPS_PER_STORM = EPISODES_PER_STORM * STEPS_PER_EPISODE
TETHER_WEIGHT       = 0.5  # Turned back on for Critic stability
CHECKPOINT_EVERY    = 10
LOG_CSV             = os.path.join(OUT_DIR, "per_storm_log.csv")
HOF_NPZ             = os.path.join(OUT_DIR, "hof_per_storm.npz")
HOF_PKL             = os.path.join(OUT_DIR, "hof_per_storm.pkl")


class FeatureTokenizer(nn.Module):
    def __init__(self, n_features, d_token):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_features, d_token))
        self.bias   = nn.Parameter(torch.empty(n_features, d_token))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        nn.init.zeros_(self.bias)
        
    def forward(self, x):
        return x.unsqueeze(-1) * self.weight[None] + self.bias[None]


class BCResilientFTT(nn.Module):
    def __init__(self, n_features=43, n_outputs=5, d_token=64, n_heads=4, n_layers=3, d_ff=128, dropout=0.1):
        super().__init__()
        self.tokenizer = FeatureTokenizer(n_features, d_token)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_token))
        enc = nn.TransformerEncoderLayer(d_model=d_token, nhead=n_heads, dim_feedforward=d_ff, dropout=dropout, batch_first=True, activation="gelu")
        self.transformer = nn.TransformerEncoder(enc, num_layers=n_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_token), nn.Linear(d_token, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, n_outputs))
        
    def forward(self, x):
        tokens = self.tokenizer(x)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        out = self.transformer(torch.cat([cls, tokens], dim=1))
        out = self.head(out[:, 0])
        return torch.clamp(out, min=0.0, max=1.0)


class BCFTTActor(nn.Module):
    def __init__(self, bc_bundle_path):
        super().__init__()
        with open(bc_bundle_path, "rb") as f:
            bundle = pickle.load(f)
        self.register_buffer("scaler_mean",  torch.tensor(bundle["scaler_mean"],  dtype=torch.float32))
        self.register_buffer("scaler_scale", torch.tensor(bundle["scaler_scale"], dtype=torch.float32))
        self.ftt = BCResilientFTT(**bundle["arch"])
        self.ftt.load_state_dict(bundle["model_state"])
        self.ftt.eval()
        
    def forward(self, obs):
        if obs.dim() == 1: obs = obs.unsqueeze(0)
        if obs.shape[-1] > 43: obs = obs[..., :43]
        obs_scaled = (obs - self.scaler_mean) / (self.scaler_scale + 1e-8)
        with torch.no_grad():
            return self.ftt(obs_scaled)


# ============================================================================
# CUSTOM POLICY: Uses BC-FTT as Actor, Random MLP as Critic
# ============================================================================
class BCPolicy(ActorCriticPolicy):
    def __init__(self, observation_space, action_space, lr_schedule, bc_model_path, *args, **kwargs):
        self.bc_model_path = bc_model_path
        super(BCPolicy, self).__init__(observation_space, action_space, lr_schedule, *args, **kwargs)

    def _build(self, lr_schedule):
        super(BCPolicy, self)._build(lr_schedule)
        # Overwrite the default actor network with the pretrained BC-FTT model
        self.action_net = BCFTTActor(self.bc_model_path)
        # Re-initialize the optimizer so it includes the BC model's parameters
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)
# ============================================================================


class PerStormCallback(BaseCallback):
    def __init__(self, storm_name, rbc_total, hof_data, log_rows, storm_idx):
        super().__init__(verbose=0)
        self.storm_name = storm_name
        self.rbc_total  = rbc_total
        self.hof_data   = hof_data
        self.log_rows   = log_rows
        self.storm_idx  = storm_idx
        self.episode    = 0
        self.best_of    = hof_data.get(storm_name, {}).get("spill", float("inf"))
        self._ep_obs    = []
        self._ep_acts   = []

    def _on_step(self) -> bool:
        obs  = self.locals.get("obs_tensor")
        acts = self.locals.get("actions")
        
        if obs is not None:
            o = obs.cpu().numpy() if hasattr(obs, 'cpu') else np.array(obs)
            self._ep_obs.append(o.copy())
            
        if acts is not None:
            a = acts if isinstance(acts, np.ndarray) else acts.cpu().numpy()
            a = np.clip(a, 0.0, 1.0)
            self._ep_acts.append(a.copy())

        dones = self.locals.get("dones")
        infos = self.locals.get("infos")
        if dones is None: return True

        for i, done in enumerate(dones):
            if not done: continue
            self.episode += 1
            
            info  = infos[i]
            total = info.get("running_cso", 0.0) + info.get("running_flood", 0.0)
            mft3  = total / 1e6
            ratio = (self.rbc_total - total) / max(self.rbc_total, 1.0)
            flag  = "[OK]" if total <= self.rbc_total else "[!!]"

            if total < self.best_of:
                self.best_of = total
                if self._ep_obs:
                    obs_arr  = np.concatenate(self._ep_obs, axis=0)
                    acts_arr = np.concatenate(self._ep_acts, axis=0)
                    self.hof_data[self.storm_name] = {"spill": total, "obs": obs_arr, "acts": acts_arr}

            self._ep_obs = []
            self._ep_acts = []

            self.log_rows.append({
                "storm_idx": self.storm_idx, "storm": self.storm_name, "episode": self.episode,
                "overflow_mft3": round(mft3, 4), "rbc_mft3": round(self.rbc_total / 1e6, 4),
                "ratio": round(ratio, 4), "beats_rbc": total <= self.rbc_total,
            })

            print(f"    Ep {self.episode:>2}/20 {flag} OF={mft3:>6.3f} MFt³  ratio={ratio:>+6.3f}  best={self.best_of/1e6:.3f}")

            if self.episode >= 3 and self.best_of > self.rbc_total:
                print(f"    [SKIP] Not beating RBC after {self.episode} episodes. Saving best and moving on.")
                return False

        return True


def save_hof(hof_data):
    all_obs, all_acts = [], []
    for d in hof_data.values():
        all_obs.append(d["obs"])
        all_acts.append(d["acts"])
    if all_obs:
        np.savez(HOF_NPZ, obs=np.concatenate(all_obs, 0), positions=np.concatenate(all_acts, 0))
    with open(HOF_PKL, "wb") as f:
        pickle.dump(hof_data, f)


def main():
    print("=" * 65)
    print("  Per-Storm Sequential PPO Fine-Tuning")
    print("  Actor = Pretrained BC-FTT | Critic = Random MLP")
    print("  Tether penalty ACTIVE for stable Critic training")
    print("=" * 65)

    with open(RBC_JSON) as f:
        rbc_baselines = json.load(f)

    df_storms = pd.read_csv(STORM_CSV)
    all_storms = df_storms["storm"].tolist()
    np.random.RandomState(42).shuffle(all_storms)

    env = SWMMLSTMEnv(rainfall_csv=RAINFALL_CSV, max_gate_change=1.0, reward_mode="normalized")
    env.rain_columns = [all_storms[0]]
    env.jitter_penalty_weight = 0.3
    
    # Turned back ON: Attach a FROZEN BC-FTT to the env for the tether penalty
    env.tether_weight = TETHER_WEIGHT
    env.bc_model = BCFTTActor(BC_MODEL_PATH)

    # Use our custom policy that injects BC-FTT as the TRAINABLE actor
    policy_kwargs = dict(
        net_arch=dict(pi=[], vf=[128, 128]), 
        bc_model_path=BC_MODEL_PATH
    )
    
    model = PPO(BCPolicy, env, verbose=0, policy_kwargs=policy_kwargs,
                learning_rate=1e-4, n_steps=STEPS_PER_EPISODE, batch_size=41,
                n_epochs=5, ent_coef=0.02, clip_range=0.1)
    
    print("  PPO Actor initialized strictly from BC-FTT weights.")

    hof_data = {}
    log_rows = []

    for storm_idx, storm in enumerate(all_storms):
        rbc_entry = rbc_baselines.get(storm, {})
        rbc_total = rbc_entry.get("cso", 0) + rbc_entry.get("flood", 0)

        print(f"\n[{storm_idx+1:>3}/150] {storm}")
        print(f"  RBC = {rbc_total/1e6:.3f} MFtm3")

        env.rain_columns = [storm]
        cb = PerStormCallback(storm, rbc_total, hof_data, log_rows, storm_idx)
        
        model.learn(total_timesteps=TIMESTEPS_PER_STORM, callback=cb, reset_num_timesteps=False)

        best_mft3 = hof_data.get(storm, {}).get("spill", float("nan"))
        if isinstance(best_mft3, float) and not np.isnan(best_mft3):
            best_mft3 /= 1e6
        print(f"  [OK] Best: {best_mft3:.3f} MFtm3")

        save_hof(hof_data)

        if (storm_idx + 1) % CHECKPOINT_EVERY == 0:
            ckpt_path = os.path.join(OUT_DIR, f"ppo_per_storm_{storm_idx:03d}.zip")
            model.save(ckpt_path)
            print(f"  [Checkpoint] Saved policy -> {ckpt_path}")

        if log_rows:
            header = not os.path.exists(LOG_CSV)
            pd.DataFrame(log_rows).to_csv(LOG_CSV, mode="a", header=header, index=False)
            log_rows = []

    final_zip = os.path.join(OUT_DIR, "ppo_per_storm_final.zip")
    model.save(final_zip)
    save_hof(hof_data)
    env.close()

    print("\n" + "=" * 65)
    print("  ALL 150 STORMS COMPLETE")
    print(f"  Final policy: {final_zip}")
    print(f"  HoF dataset:  {HOF_NPZ}")
    print("=" * 65)

    if os.path.exists(LOG_CSV):
        df_log = pd.read_csv(LOG_CSV)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle("Per-Storm PPO — Best Episode per Storm", fontsize=13, fontweight="bold")

        best_per_storm = df_log.groupby("storm_idx").apply(lambda g: g.loc[g["overflow_mft3"].idxmin()])
        
        ax = axes[0]
        ax.scatter(best_per_storm.index, best_per_storm["overflow_mft3"], s=18, alpha=0.7, color="steelblue", label="PPO best")
        ax.scatter(best_per_storm.index, best_per_storm["rbc_mft3"], s=12, alpha=0.5, color="tomato", marker="x", label="RBC")
        ax.set_xlabel("Storm (random training order)")
        ax.set_ylabel("Overflow (MFtm3)")
        ax.set_title("Best Episode Overflow vs RBC")
        ax.legend(); ax.grid(True, alpha=0.3)

        ax = axes[1]
        beat = (best_per_storm["overflow_mft3"] <= best_per_storm["rbc_mft3"])
        ax.bar(best_per_storm.index, best_per_storm["overflow_mft3"] / best_per_storm["rbc_mft3"],
               color=["seagreen" if b else "tomato" for b in beat], alpha=0.7, width=1.0)
        ax.axhline(1.0, color="black", linestyle="--", linewidth=1.5)
        ax.set_xlabel("Storm (random training order)")
        ax.set_ylabel("PPO / RBC overflow ratio")
        ax.set_title(f"Beat RBC: {beat.sum()}/{len(beat)} storms ({beat.mean()*100:.0f}%)")
        ax.grid(True, axis="y", alpha=0.3)

        plt.savefig(os.path.join(OUT_DIR, "per_storm_summary.png"), dpi=150)
        plt.close()
        print("  Summary plot saved.")

if __name__ == "__main__":
    main()