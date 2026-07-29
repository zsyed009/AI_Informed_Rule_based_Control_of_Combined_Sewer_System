import os
import sys
import gc
import json
import zipfile
import pickle
import joblib
import subprocess
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pyswmm import Simulation, Nodes, Links, RainGages
from collections import deque
from gymnasium import spaces

script_dir = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.abspath(os.path.join(script_dir, "..", ".."))

sys.path.append(_PROJ_ROOT)
sys.path.append(os.path.join(_PROJ_ROOT, "env"))

from env.swmm_rl_env import SWMMLSTMEnv as SWMMLSTMEnv_MLP, CONTROL_DT, STORAGE_IDS, S_FULL, CSO_OUTFALL_IDS, ORIFICE_IDS, PUMP_IDS, UPSTREAM_JCTS
from models.train_bc_rbc import RBCCloneModel

# Paths
FULL_RAIN = os.path.join(_PROJ_ROOT, "data", "unified_precipitation.csv")
if not os.path.exists(FULL_RAIN):
    FULL_RAIN = os.path.join(_PROJ_ROOT, "data", "unified_precipitation.csv")

RBC_JSON = os.path.join(_PROJ_ROOT, "data", "rbc_baselines.json")
if not os.path.exists(RBC_JSON):
    RBC_JSON = os.path.join(_PROJ_ROOT, "data", "rbc_baselines.json")

ORIGINAL_INP = os.path.join(_PROJ_ROOT, "model", "7MPF_CSO_08.inp")
if not os.path.exists(ORIGINAL_INP):
    ORIGINAL_INP = os.path.join(_PROJ_ROOT, "model", "7MPF_CSO_08.inp")

HOF_DIR = os.path.join(_PROJ_ROOT, "models", "Std_DT")

BC_PKL = os.path.join(_PROJ_ROOT, "models", "bc_ftt", "bc_ftt.pkl")
if not os.path.exists(BC_PKL):
    BC_PKL = os.path.join(_PROJ_ROOT, "models", "bc_ftt.pkl")

PPO_ZIP = os.path.join(_PROJ_ROOT, "models", "ppo_per_storm", "ppo_per_storm_final.zip")

CLASS_TO_POS = {0: 0.0, 1: 0.25, 2: 1.0}

# Load baseline storms with CSO > 0
with open(RBC_JSON, "r") as f:
    rbc_data = json.load(f)
cso_storms = [k for k, v in rbc_data.items() if v["cso"] > 0.0]
print(f"Loaded {len(cso_storms)} storms with RBC CSO > 0")

# Load Rain Data
df_rain = pd.read_csv(FULL_RAIN, index_col=0)
rain_data = {col: np.concatenate([df_rain[col].values, np.zeros(20)]) for col in df_rain.columns}

# Re-define Fair environment for programmatic runs
class SWMMLSTMEnv_MLP_Fair(SWMMLSTMEnv_MLP):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.action_dim = 5
        self.action_space = spaces.Box(low=0.0, high=1.0, shape=(5,), dtype=np.float32)

    def step(self, action):
        self.target_positions[0] = float(np.clip(action[0], 0.0, 1.0))
        self.target_positions[1] = float(np.clip(action[1], 0.0, 1.0))
        self.target_positions[2] = float(np.clip(action[2], 0.0, 1.0))
        self.target_positions[3] = float(np.clip(action[3], 0.0, 1.0))
        self.target_positions[4] = 0.0
        self.target_positions[5] = 0.0
        self.target_positions[6] = float(np.clip(action[4], 0.0, 1.0))
        
        delta = self.target_positions - self.gate_positions
        delta_clipped = np.clip(delta, -self.max_gate_change, self.max_gate_change)
        new_positions = np.clip(self.gate_positions + delta_clipped, 0.0, 1.0)
        
        self.action_queue.append(new_positions.copy())
        applied = self.action_queue[0]
        
        for i, oid in enumerate(ORIFICE_IDS):
            self.orifices[oid].target_setting = float(applied[i])
        for pid in PUMP_IDS:
            self.pumps[pid].target_setting = 1.0

        rain_idx = min(self.t, len(self.current_rain) - 1)
        self.rg.total_precip = float(self.current_rain[rain_idx]) if self.current_rain[rain_idx] > 0 else 0.0

        self.sim.__next__()
        self.t += 1

        reward = 0.0
        terminated = self.t >= self.T
        
        obs = self._get_obs()
        self.gate_positions = new_positions
        self.prev_depths = np.array([self.storages[s].depth for s in STORAGE_IDS])

        info = {
            "cso_rate": sum(max(0, c.total_inflow) for c in self.cso_outs),
            "flood_rate": sum(max(0, n.flooding) for n in self.junctions) +
                         sum(max(0, self.storages[s].flooding) for s in STORAGE_IDS)
        }
        
        self.running_cso += info["cso_rate"] * CONTROL_DT
        self.running_flood += info["flood_rate"] * CONTROL_DT
        
        info["running_cso"] = self.running_cso
        info["running_flood"] = self.running_flood
        
        return obs, reward, terminated, False, info


# SWMM-compatible 33 feature indices from 43 core features
SWMM_FEAT_INDICES_IN_43 = (
    list(range(0, 4))   +  # Storage depths
    list(range(8, 12))  +  # Storage volumes
    list(range(12, 16)) +  # Inflows + interceptor depths
    list(range(16, 20)) +  # CSO outfall inflows
    list(range(26, 33)) +  # Gate positions
    list(range(33, 43))    # Upstream junction depths
)

OUT_CSV_PRIMARY   = os.path.join(_PROJ_ROOT, "data", "150_storms_evaluation.csv")
OUT_CSV_SECONDARY = os.path.join(_PROJ_ROOT, "data", "150_storms_evaluation_final.csv")
os.makedirs(os.path.dirname(OUT_CSV_PRIMARY), exist_ok=True)
os.makedirs(os.path.dirname(OUT_CSV_SECONDARY), exist_ok=True)

# Load BC-FTT Transformer model
def load_bc_ftt_model():
    if not os.path.exists(BC_PKL):
        raise FileNotFoundError(f"BC model not found at {BC_PKL}")
    with open(BC_PKL, "rb") as f:
        bundle = pickle.load(f)
    
    # Check model class/state
    if "model" in bundle:
        model = bundle["model"]
        model.eval()
        return model, bundle.get("scaler_mean", 0.0), bundle.get("scaler_scale", 1.0)
    elif "model_state" in bundle:
        from pipeline.swmm_evaluation_scripts.evaluate_table2_table3 import BCResilientFTT
        model = BCResilientFTT(n_features=43, n_outputs=5)
        model.load_state_dict(bundle["model_state"])
        model.eval()
        return model, bundle.get("scaler_mean", 0.0), bundle.get("scaler_scale", 1.0)
    else:
        raise KeyError("Invalid BC pickle file format.")

# Load PPO Model
def load_ppo_mlp_model(env):
    from stable_baselines3 import PPO
    if not os.path.exists(PPO_ZIP):
        raise FileNotFoundError(f"PPO model not found at {PPO_ZIP}")
    model = PPO.load(PPO_ZIP, env=env)
    return model

# Load all 9 Decision Tree models (Depths 1 through 9)
def load_dt_models():
    dt_models = {}
    std_dt_dir = os.path.join(_PROJ_ROOT, "models", "Std_DT")
    for depth in range(1, 10):
        pkl_path = os.path.join(std_dt_dir, f"dt_hof_depth_{depth}.pkl")
        if not os.path.exists(pkl_path):
            pkl_path = os.path.join(std_dt_dir, f"dt_hof_depth{depth}.pkl")
        if os.path.exists(pkl_path):
            with open(pkl_path, "rb") as f:
                data = pickle.load(f)
                dt_models[depth] = data["model"]
            print(f"  Loaded DT Depth {depth} model from {pkl_path}")
        else:
            print(f"  [Warning] DT Depth {depth} model file missing: {pkl_path}")
    return dt_models

def run_ppo_storm(ppo_model, env, storm):
    env.force_next_storm = storm
    obs, info = env.reset()
    done = False
    while not done:
        action, _ = ppo_model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    return env.running_cso

def run_bc_storm(bc_model, scaler_mean, scaler_scale, env, storm):
    env.force_next_storm = storm
    obs, info = env.reset()
    done = False
    while not done:
        if obs.shape[0] > 43:
            obs_core = obs[:43]
        else:
            obs_core = obs
        obs_s = (obs_core - scaler_mean) / (scaler_scale + 1e-8)
        t_obs = torch.tensor(obs_s, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            action = bc_model(t_obs).cpu().numpy()[0]
        action = np.clip(action, 0.0, 1.0)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    return env.running_cso

def run_dt_storm(dt_model, env, storm):
    env.force_next_storm = storm
    obs, info = env.reset()
    done = False
    while not done:
        if obs.shape[0] > 43:
            obs_core = obs[:43]
        else:
            obs_core = obs
        obs_swmm = obs_core[SWMM_FEAT_INDICES_IN_43]
        action = dt_model.predict(obs_swmm.reshape(1, -1))[0]
        action = np.clip(action, 0.0, 1.0)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    return env.running_cso

def run_random_storm(env, storm, seed=42):
    env.force_next_storm = storm
    obs, info = env.reset()
    done = False
    rng = np.random.RandomState(seed + abs(hash(storm)) % 10000)
    while not done:
        action = rng.uniform(0.0, 1.0, size=(5,)).astype(np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    return env.running_cso

def main():
    print("=" * 70)
    print("  150-STORM FULL EVALUATION (PPO, BC-FTT, DT Depths 1-9, Random, RBC)")
    print("  Output Target: D:\\PhD research\\Optimal Transport\\cso_control_pipeline\\data\\150_storms_evaluation.csv")
    print("=" * 70)
    
    # Setup Fair Environment
    env = SWMMLSTMEnv_MLP_Fair(rainfall_csv=FULL_RAIN, max_gate_change=1.0)
    
    bc_model, bc_mean, bc_scale = load_bc_ftt_model()
    ppo_model = load_ppo_mlp_model(env)
    dt_models = load_dt_models()
    
    results = []
    
    for i, storm in enumerate(cso_storms):
        rbc_val = rbc_data[storm]["cso"]
        print(f"\n[{i+1}/{len(cso_storms)}] Storm: {storm} | RBC CSO: {rbc_val:,.0f} cu.ft")
        
        # Calculate Peak 1-hour Rain
        rain_ts = df_rain[storm].values
        peak_1hr_rain = 0.0
        if len(rain_ts) >= 4:
            peak_1hr_rain = max(np.sum(rain_ts[j:j+4]) for j in range(len(rain_ts)-3))
            
        row = {
            "storm": storm,
            "rbc_cso": rbc_val,
            "peak_1hr_rain": peak_1hr_rain
        }
        
        # 1. PPO MLP Evaluation
        try:
            cso_ppo = run_ppo_storm(ppo_model, env, storm)
            row["ppo_cso"] = cso_ppo
            print(f"  PPO MLP   : {cso_ppo:,.0f} cu.ft")
        except Exception as e:
            print(f"  [Error] PPO: {e}")
            row["ppo_cso"] = np.nan
            
        # 2. BC-FTT Evaluation
        try:
            cso_bc = run_bc_storm(bc_model, bc_mean, bc_scale, env, storm)
            row["bc_cso"] = cso_bc
            print(f"  BC-FTT    : {cso_bc:,.0f} cu.ft")
        except Exception as e:
            print(f"  [Error] BC: {e}")
            row["bc_cso"] = np.nan
            
        # 3. Decision Trees Depths 1 through 9
        for depth in range(1, 10):
            if depth in dt_models:
                try:
                    cso_dt = run_dt_storm(dt_models[depth], env, storm)
                    row[f"dt_depth{depth}_cso"] = cso_dt
                    print(f"  DT Depth {depth}: {cso_dt:,.0f} cu.ft")
                except Exception as e:
                    print(f"  [Error] DT Depth {depth}: {e}")
                    row[f"dt_depth{depth}_cso"] = np.nan
            else:
                row[f"dt_depth{depth}_cso"] = np.nan
                
        # 4. Random Control Policy
        try:
            cso_rand = run_random_storm(env, storm)
            row["random_cso"] = cso_rand
            print(f"  Random    : {cso_rand:,.0f} cu.ft")
        except Exception as e:
            print(f"  [Error] Random: {e}")
            row["random_cso"] = np.nan
            
        results.append(row)
        
        # Save intermediate progress every 5 storms
        if (i+1) % 5 == 0 or (i+1) == len(cso_storms):
            df_res = pd.DataFrame(results)
            try:
                df_res.to_csv(OUT_CSV_PRIMARY, index=False)
            except Exception as e_save:
                print(f"  [Warning] Could not write to primary CSV (file locked): {e_save}")
                
            try:
                df_res.to_csv(OUT_CSV_SECONDARY, index=False)
            except Exception as e_save:
                print(f"  [Warning] Could not write to secondary CSV (file locked): {e_save}")
                
            print(f"--> [Progress ({i+1}/{len(cso_storms)})] Processed {i+1} storms")
            
    env.close()
    print("\n" + "=" * 70)
    print("  150-STORM FULL EVALUATION COMPLETE!")
    print(f"  Primary Output  : {OUT_CSV_PRIMARY}")
    print(f"  Secondary Output: {OUT_CSV_SECONDARY}")
    print("=" * 70)

if __name__ == "__main__":
    main()
