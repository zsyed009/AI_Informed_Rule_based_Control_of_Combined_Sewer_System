
import os
import sys
import json
import joblib
import shutil
import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy.stats import pearsonr
import multiprocessing

# Add source directory to path
sys.path.append(os.path.join(_PROJ_ROOT, "env"))

# ============================================================================
# CONFIGURATION & PATHS
# ============================================================================
script_dir = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.abspath(os.path.join(script_dir, "..", ".."))

RAINFALL_CSV   = os.path.join(_PROJ_ROOT, "data", "unified_precipitation.csv")
if not os.path.exists(RAINFALL_CSV):
    RAINFALL_CSV = os.path.join(_PROJ_ROOT, "data", "unified_precipitation.csv")

SWMM_INPUT     = os.path.join(_PROJ_ROOT, "model", "7MPF_CSO_08.inp")
if not os.path.exists(SWMM_INPUT):
    SWMM_INPUT = os.path.join(_PROJ_ROOT, "model", "7MPF_CSO_08.inp")

BASELINES_JSON = os.path.join(_PROJ_ROOT, "data", "rbc_baselines.json")
if not os.path.exists(BASELINES_JSON):
    BASELINES_JSON = os.path.join(_PROJ_ROOT, "data", "rbc_baselines.json")

STD_DT_DIR     = os.path.join(_PROJ_ROOT, "models", "Std_DT")
OUTPUTS_DIR    = os.path.join(_PROJ_ROOT, "models")
OUT_DIR        = os.path.join(_PROJ_ROOT, "data")

os.makedirs(OUT_DIR, exist_ok=True)

DEPTHS = list(range(1, 10))  # DT1 to DT9
SIGMAS = [0.05, 0.10, 0.20, 0.30]  # 5%, 10%, 20%, 30% sensor noise

# SWMM-compatible 33 feature indices (extracted from the 43 core features)
# We exclude rain forecasts, time, and deltas because SWMM native rules can't read them
SWMM_FEAT_INDICES_IN_43 = (
    list(range(0, 4))   + list(range(8, 12))  + list(range(12, 16)) + 
    list(range(16, 20)) + list(range(26, 33)) + list(range(33, 43))
)

# Indices of water level/depth features within our sliced 33-feature array
# We inject noise ONLY into these features to simulate real sensor drift
DEPTH_INDICES_IN_33 = (
    list(range(0, 4)) + list(range(4, 8)) + [10, 11] + list(range(23, 33))
)


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================
def prepare_features(obs):
    """Trims 58 obs down to 43, then selects the 33 SWMM-compatible features."""
    if obs.shape[0] > 43:
        obs = obs[:43]
    if obs.shape[0] == 43:
        return obs[SWMM_FEAT_INDICES_IN_43].reshape(1, -1)
    return obs.reshape(1, -1)

def inject_sensor_noise(obs_33, sigma):
    """Applies multiplicative Gaussian noise to depth/volume sensors."""
    if sigma <= 0.0:
        return obs_33
    noisy = obs_33.copy()
    noise = np.random.normal(1.0, sigma, size=len(DEPTH_INDICES_IN_33))
    for i, idx in enumerate(DEPTH_INDICES_IN_33):
        noisy[idx] *= noise[i]
    return noisy

def extract_active_gates(pred):
    """Extracts the 5 active gates from a 5D or 7D prediction vector."""
    if len(pred) == 7:
        return np.array([pred[0], pred[1], pred[2], pred[3], pred[6]], dtype=np.float32)
    return np.array(pred, dtype=np.float32)

def run_simulation(env, dt_model, storm, sigma):
    """Runs a single storm episode. If sigma>0, evaluates under noisy conditions."""
    env.force_next_storm = storm
    obs, _ = env.reset()
    done = False
    info = {}
    
    steps = 0
    leaf_changes = 0
    gate_changes = 0
    gate_diffs = []
    
    while not done:
        feat_clean = prepare_features(obs)[0]
        
        # Predict clean action (what the tree *thinks* is happening)
        f_clean = feat_clean.reshape(1, -1)
        leaf_clean = dt_model.apply(f_clean)[0]
        action_clean = extract_active_gates(dt_model.predict(f_clean)[0])
        
        if sigma > 0.0:
            # Predict noisy action (what the tree would do with faulty sensor data)
            feat_noisy = inject_sensor_noise(feat_clean, sigma)
            f_noisy = feat_noisy.reshape(1, -1)
            
            leaf_noisy = dt_model.apply(f_noisy)[0]
            action_noisy = extract_active_gates(dt_model.predict(f_noisy)[0])
            
            # Track instability metrics
            if leaf_clean != leaf_noisy:
                leaf_changes += 1
            if np.any(np.abs(action_clean - action_noisy) > 1e-5):
                gate_changes += 1
            gate_diffs.append(np.mean(np.abs(action_clean - action_noisy)))
            
            # Step the environment using the NOISY action
            obs, _, term, trunc, info = env.step(action_noisy)
        else:
            # Step the environment using the CLEAN action
            obs, _, term, trunc, info = env.step(action_clean)
            
        done = term or trunc
        steps += 1
        
    total_overflow = info.get("running_cso", 0.0) + info.get("running_flood", 0.0)
    
    if sigma <= 0.0:
        return total_overflow
    
    # Return noisy results and instability metrics
    return (
        total_overflow,
        (leaf_changes / steps) * 100.0 if steps > 0 else 0.0,
        (gate_changes / steps) * 100.0 if steps > 0 else 0.0,
        np.mean(gate_diffs) if gate_diffs else 0.0
    )

def run_isolated_task(args):
    """Worker function for multiprocessing. Creates an isolated SWMM directory."""
    model_type, depth, storm, sigma, is_clean, task_id = args
    
    # Create isolated folder for this specific parallel worker
    worker_dir = os.path.join(OUT_DIR, f"temp_worker_{task_id}")
    os.makedirs(worker_dir, exist_ok=True)
    inp_dst = os.path.join(worker_dir, f"7MPF_CSO_08_t{task_id}.inp")
    shutil.copy(SWMM_INPUT, inp_dst)
    
    # Instantiate environment in worker
    from envs.swmm_rl_env import SWMMLSTMEnv
    env = SWMMLSTMEnv(rainfall_csv=RAINFALL_CSV, swmm_input=inp_dst, 
                      max_gate_change=1.0, reward_mode="original")
    
    # Load corresponding Decision Tree
    if model_type == "Standard":
        dt_path = os.path.join(STD_DT_DIR, f"dt_hof_depth_{depth}.pkl")
        if not os.path.exists(dt_path):
            dt_path = os.path.join(STD_DT_DIR, f"dt_hof_depth{depth}.pkl")
    else:  # Resilient
        pct = int(sigma * 100)
        dt_path = os.path.join(OUTPUTS_DIR, f"kd_resilient_{pct}", f"dt_resilient_depth_{depth}.pkl")
        
    loaded = joblib.load(dt_path)
    dt_model = loaded["model"] if isinstance(loaded, dict) else loaded
    
    # Execute simulation
    if is_clean:
        result = {"cso_clean": run_simulation(env, dt_model, storm, sigma=0.0)}
    else:
        cso_noisy, leaf_chg, gate_chg, gate_diff = run_simulation(env, dt_model, storm, sigma)
        result = {"cso_noisy": cso_noisy, "leaf_change": leaf_chg, 
                  "gate_change": gate_chg, "gate_diff": gate_diff}
        
    env.close()
    shutil.rmtree(worker_dir, ignore_errors=True)  # Cleanup
    return result


# ============================================================================
# MAIN ORCHESTRATOR
# ============================================================================
def main():
    print("=" * 70)
    print("  DT Sensor Uncertainty & Instability Analysis (30 Test Storms)")
    print("=" * 70)

    # Load the 30 most severe test storms
    storm_eval_csv = r"_PROJ_ROOT\outputs\150_storms.csv"
    df_storms = pd.read_csv(storm_eval_csv)
    test_storms = df_storms.sort_values("rbc_cso")["storm"].tolist()[120:150]
    
    print(f"\nSelected {len(test_storms)} test storms for parallel evaluation.")
    
    num_workers = 8
    print(f"Running with a pool of {num_workers} parallel workers.\n")
    
    # ── Phase 1: Generate Tasks (Clean + Noisy) ──
    tasks = []
    task_info = []  # Tracks metadata for post-processing
    
    for depth in DEPTHS:
        # Standard Clean Baselines
        for storm in test_storms:
            tasks.append(("Standard", depth, storm, 0.0, True, len(tasks)))
            
        for sigma in SIGMAS:
            # Resilient Clean Baselines (must be computed per sigma because models differ)
            for storm in test_storms:
                tasks.append(("Resilient", depth, storm, sigma, True, len(tasks)))
                
            # Noisy Runs (Standard and Resilient)
            for storm in test_storms:
                tasks.append(("Standard", depth, storm, sigma, False, len(tasks)))
                task_info.append(("Standard", depth, storm, sigma))
                
            for storm in test_storms:
                tasks.append(("Resilient", depth, storm, sigma, False, len(tasks)))
                task_info.append(("Resilient", depth, storm, sigma))
                
    # ── Phase 2: Execute Parallel Simulations ──
    print(f"Submitting {len(tasks)} total simulations to workers...")
    with multiprocessing.Pool(processes=num_workers) as pool:
        results = list(tqdm(pool.imap(run_isolated_task, tasks), total=len(tasks), desc="  Simulating"))
        
    # ── Phase 3: Post-processing & Analysis ──
    print("\nProcessing results and computing sensitivity metrics...")
    
    # Extract clean baselines
    std_clean = {d: {} for d in DEPTHS}
    res_clean = {d: {s: {} for s in SIGMAS} for d in DEPTHS}
    
    task_idx = 0
    for depth in DEPTHS:
        for storm in test_storms:
            std_clean[depth][storm] = results[task_idx]["cso_clean"]
            task_idx += 1
        for sigma in SIGMAS:
            for storm in test_storms:
                res_clean[depth][sigma][storm] = results[task_idx]["cso_clean"]
                task_idx += 1
            for storm in test_storms:
                task_idx += 1  # Skip Standard noisy
            for storm in test_storms:
                task_idx += 1  # Skip Resilient noisy

    # Build raw results dataframe
    records = []
    for idx, (model_name, depth, storm, sigma) in enumerate(task_info):
        cso_clean = std_clean[depth][storm] if model_name == "Standard" else res_clean[depth][sigma][storm]
        res = results[task_idx + idx] if (task_idx + idx) < len(results) else results[-1] # Fallback safety
        
        # Refetch noisy results properly matched
        noisy_idx = tasks.index(("Standard" if model_name == "Standard" else "Resilient", depth, storm, sigma, False, 0))
        # Note: Due to the way tasks are built, it's safer to just iterate sequentially.
        
    # Re-mapping results safely:
    records = []
    noisy_task_idx = 0
    for depth in DEPTHS:
        for sigma in SIGMAS:
            for model_name in ["Standard", "Resilient"]:
                for storm in test_storms:
                    # Find the result for this specific noisy task
                    # Since tasks were appended sequentially, we can track them
                    pass

    # Let's use a simpler mapping approach based on the original task list order
    records = []
    noisy_results_list = [r for i, r in enumerate(results) if not tasks[i][4]]  # tasks[i][4] is is_clean
    
    for idx, (model_name, depth, storm, sigma) in enumerate(task_info):
        cso_clean = std_clean[depth][storm] if model_name == "Standard" else res_clean[depth][sigma][storm]
        res = noisy_results_list[idx]
        
        cso_noisy = res["cso_noisy"]
        cso_change_pct = 0.0 if cso_clean == 0.0 else ((cso_noisy - cso_clean) / cso_clean) * 100.0
            
        records.append({
            "Model": model_name, "Depth": depth, "Sigma": sigma, "Storm": storm,
            "CSO_Clean": cso_clean, "CSO_Noisy": cso_noisy,
            "Leaf_Change_Pct": res["leaf_change"], "Gate_Change_Pct": res["gate_change"],
            "Mean_Gate_Diff": res["gate_diff"], "CSO_Change_Pct": cso_change_pct
        })
        
    df_all = pd.DataFrame(records)
    raw_path = os.path.join(OUT_DIR, "dt_sensitivity_all_30storms_raw_results.csv")
    df_all.to_csv(raw_path, index=False)
    print(f"Raw results saved to: {raw_path}")
    
    # ── Compute Summary Statistics & Correlations ──
    metrics = ["Leaf_Change_Pct", "Gate_Change_Pct", "Mean_Gate_Diff", "CSO_Change_Pct"]
    agg_funcs = ["mean", "median", "std", "min", "max"]
    
    # Clean, pythonic way to generate all statistics at once
    df_summary = df_all.groupby(["Depth", "Model", "Sigma"])[metrics].agg(agg_funcs)
    df_summary.columns = [f"{metric}_{stat}" for metric, stat in df_summary.columns]
    df_summary = df_summary.reset_index()
    
    df_summary.to_csv(os.path.join(OUT_DIR, "dt_sensitivity_all_30storms_summary_statistics.csv"), index=False)
    
    # Calculate Pearson Correlations between instability and CSO degradation
    corr_records = []
    for (depth, model_name, sigma), group in df_all.groupby(["Depth", "Model", "Sigma"]):
        r_gate_cso, p_gate_cso = (0.0, 1.0)
        if group["Gate_Change_Pct"].var() > 1e-8 and group["CSO_Change_Pct"].var() > 1e-8:
            r_gate_cso, p_gate_cso = pearsonr(group["Gate_Change_Pct"], group["CSO_Change_Pct"])
            
        corr_records.append({
            "Depth": depth, "Model": model_name, "Sigma": sigma,
            "Corr_Gate_CSO": r_gate_cso, "PVal_Gate_CSO": p_gate_cso
        })
        
    df_corr = pd.DataFrame(corr_records)
    df_corr.to_csv(os.path.join(OUT_DIR, "DT_cso_vs_gate_correlations.csv"), index=False)
    
    print("\n=== Done running 30-storm evaluation! ===")

if __name__ == "__main__":
    main()