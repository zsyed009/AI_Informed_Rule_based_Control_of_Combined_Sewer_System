import os
import sys
import pickle
import joblib
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Add path to SWMM environment
sys.path.append(os.path.join(_PROJ_ROOT, "env"))
sys.path.append(_PROJ_ROOT)
from envs.swmm_rl_env import SWMMLSTMEnv

# Paths
_PROJ_ROOT = _PROJ_ROOT
RAINFALL_CSV = os.path.join(_PROJ_ROOT, "data", "unified_precipitation.csv")
if not os.path.exists(RAINFALL_CSV):
    RAINFALL_CSV = os.path.join(_PROJ_ROOT, "data", "unified_precipitation.csv")

SWMM_INPUT = os.path.join(_PROJ_ROOT, "model", "7MPF_CSO_08.inp")

STD_DT8_PATH = os.path.join(_PROJ_ROOT, "models", "Std_DT", "dt_hof_depth_8.pkl")
if not os.path.exists(STD_DT8_PATH):
    STD_DT8_PATH = os.path.join(_PROJ_ROOT, "models", "Std_DT", "dt_hof_depth8.pkl")

RES_DT8_PATH = os.path.join(_PROJ_ROOT, "models", "kd_resilient_20", "dt_resilient_depth_8.pkl")

OUT_DIR = os.path.join(_PROJ_ROOT, "plots", "plot10_sensor_sensitivity")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(ART_DIR, exist_ok=True)

# Feature Indices
SWMM_FEAT_INDICES_IN_43 = (
    list(range(0, 4))   +  # Storage depths
    list(range(8, 12))  +  # Storage volumes
    list(range(12, 16)) +  # Inflows + interceptor depths
    list(range(16, 20)) +  # CSO outfall inflows
    list(range(26, 33)) +  # Gate positions
    list(range(33, 43))    # Upstream junction depths
)

DEPTH_INDICES_IN_33 = (
    list(range(0, 4))   +  # Storage depths
    list(range(4, 8))   +  # Storage volumes
    [10, 11]            +  # Interceptor depths
    list(range(23, 33))    # Upstream jct depths
)

def get_dt_feat(obs):
    if obs.shape[0] > 43:
        obs = obs[:43]
    if obs.shape[0] == 43:
        return obs[SWMM_FEAT_INDICES_IN_43].reshape(1, -1)
    return obs.reshape(1, -1)

def corrupt_obs(obs_33, sigma, rng):
    if sigma <= 0.0:
        return obs_33
    noisy = obs_33.copy()
    noise = rng.normal(1.0, sigma, size=len(DEPTH_INDICES_IN_33))
    for i, idx in enumerate(DEPTH_INDICES_IN_33):
        noisy[idx] *= noise[i]
    return noisy

def extract_action(pred):
    if len(pred) == 7:
        return np.array([pred[0], pred[1], pred[2], pred[3], pred[6]], dtype=np.float32)
    else:
        return np.array(pred, dtype=np.float32)

def run_simulation(dt_model, storm, noise_sigma=0.0, seed=42):
    worker_dir = os.path.join(_PROJ_ROOT, "scratch", f"temp_dt8_jitter_run_{seed}")
    os.makedirs(worker_dir, exist_ok=True)
    inp_dst = os.path.join(worker_dir, "temp_run.inp")
    shutil.copy(SWMM_INPUT, inp_dst)
    
    env = SWMMLSTMEnv(
        rainfall_csv=RAINFALL_CSV,
        swmm_input=inp_dst,
        max_gate_change=1.0,
        reward_mode="original"
    )
    env.force_next_storm = storm
    obs, _ = env.reset()
    done = False
    
    rng = np.random.default_rng(seed)
    gate_history = []
    
    while not done:
        feat_clean = get_dt_feat(obs)[0]
        if noise_sigma > 0.0:
            feat_noisy = corrupt_obs(feat_clean, noise_sigma, rng)
        else:
            feat_noisy = feat_clean
            
        pred = dt_model.predict(feat_noisy.reshape(1, -1))[0]
        action = extract_action(pred)
        action = np.clip(action, 0.0, 1.0)
        
        gate_history.append(action.copy())
        
        obs, _, term, trunc, _ = env.step(action)
        done = term or trunc
        
    env.close()
    try:
        shutil.rmtree(worker_dir)
    except:
        pass
        
    return np.array(gate_history)

def main():
    storm = "Empirical_task_1pcp_24100"
    print(f"Executing DT-8 Gate Trajectory Simulations on Benchmark Storm: {storm}...")
    
    # Load Models
    loaded_std = joblib.load(STD_DT8_PATH)
    dt_std = loaded_std["model"] if isinstance(loaded_std, dict) and "model" in loaded_std else loaded_std
    
    loaded_res = joblib.load(RES_DT8_PATH)
    dt_res = loaded_res["model"] if isinstance(loaded_res, dict) and "model" in loaded_res else loaded_res
    
    # 1. Clean Run (Standard DT8, Noiseless Reference)
    print("  [1/3] Running Clean Reference (Standard DT-8, 0% Noise)...")
    gates_clean = run_simulation(dt_std, storm, noise_sigma=0.0)
    
    # 2. Standard DT8 under 20% Noise
    print("  [2/3] Running Standard DT-8 under 20% Sensor Noise...")
    gates_std_noisy = run_simulation(dt_std, storm, noise_sigma=0.20, seed=42)
    
    # 3. Resilient DT8 under 20% Noise
    print("  [3/3] Running Uncertainty-Trained Resilient DT-8 under 20% Sensor Noise...")
    gates_res_noisy = run_simulation(dt_res, storm, noise_sigma=0.20, seed=42)
    
    # Time axis (15 min = 0.25 hours)
    time_steps = len(gates_clean)
    time_hours = np.arange(time_steps) * 0.25
    
    # Save CSV
    df_out = pd.DataFrame({"Time_Hours": time_hours})
    for g in range(5):
        df_out[f"clean_gate_{g}"] = gates_clean[:, g]
        df_out[f"std_noisy_gate_{g}"] = gates_std_noisy[:, g]
        df_out[f"res_noisy_gate_{g}"] = gates_res_noisy[:, g]
        
    csv_path = os.path.join(OUT_DIR, "dt8_gate_jitter_time_series.csv")
    df_out.to_csv(csv_path, index=False)
    print(f"Saved DT-8 time series data to: {csv_path}")
    
    # ------------------------------------------------------------------
    # Plotting (Matching Exact Reference Layout & Academic Styling)
    # ------------------------------------------------------------------
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.weight": "normal",
        "axes.labelweight": "normal",
        "axes.titleweight": "normal",
        "font.size": 11,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    })
    
    fig, axes = plt.subplots(5, 1, figsize=(12, 10), sharex=True, gridspec_kw={'hspace': 0.05})
    
    gate_labels = [
        "(a) Gate 1360 (7M Basin Inlet A)",
        "(b) Gate 1360_B (7M Basin Inlet B)",
        "(c) Gate 3530 (PF Basin Inlet A)",
        "(d) Gate 3530_B (PF Basin Inlet B)",
        "(e) Gate 35263 (Shiawassee Gate)"
    ]
    
    for g in range(5):
        ax = axes[g]
        ax.grid(True, linestyle=":", alpha=0.5, zorder=1)
        
        # 1. Clean Reference: Black dotted line
        ax.plot(time_hours, gates_clean[:, g], color="black", linestyle=":", linewidth=1.8, label="Clean Reference (Noiseless)", zorder=3)
        
        # 2. Standard DT8 under 20% Noise: Red solid line
        ax.plot(time_hours, gates_std_noisy[:, g], color="#E53E3E", linestyle="-", linewidth=1.2, alpha=0.85, label="Standard DT8 (under 20% Noise)", zorder=4)
        
        # 3. Uncertainty Trained DT8 under 20% Noise: Blue solid line
        ax.plot(time_hours, gates_res_noisy[:, g], color="#3182CE", linestyle="-", linewidth=1.5, alpha=0.9, label="Uncertainty Trained DT8 (under 20% Noise)", zorder=5)
        
        ax.set_ylim(-0.05, 1.05)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_ylabel("Gate Setting [0, 1]", fontweight="normal")
        
        # Text label (non-bold, inside white box)
        ax.text(0.01, 0.95, gate_labels[g], transform=ax.transAxes, fontsize=10.5, fontweight="normal", va="top", ha="left", bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=2))
        
        if g == 0:
            ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0")
            
    axes[-1].set_xlabel("Storm Time (hours)", fontweight="normal")
    axes[-1].set_xlim(0, time_hours[-1])
    
    plt.tight_layout()
    
    png_out = os.path.join(OUT_DIR, "dt8_gate_jitter_suppression.png")
    pdf_out = os.path.join(OUT_DIR, "dt8_gate_jitter_suppression.pdf")
    
    plt.savefig(png_out, dpi=300, bbox_inches="tight")
    plt.savefig(pdf_out, bbox_inches="tight")
    plt.close()
    
    # Copy to artifacts directory
    shutil.copy(png_out, os.path.join(ART_DIR, "dt8_gate_jitter_suppression.png"))
    shutil.copy(pdf_out, os.path.join(ART_DIR, "dt8_gate_jitter_suppression.pdf"))
    
    print(f"\n[Success] Generated DT-8 Jitter Suppression Plot:")
    print(f"  PNG: {png_out}")
    print(f"  PDF: {pdf_out}")

if __name__ == "__main__":
    main()
