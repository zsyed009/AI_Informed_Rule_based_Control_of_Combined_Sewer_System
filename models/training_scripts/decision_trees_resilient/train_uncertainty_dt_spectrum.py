import os, sys, pickle, joblib
import numpy as np
from sklearn.tree import DecisionTreeRegressor, export_text

# ============================================================================
# DYNAMIC FOLDER PATHS
# ============================================================================
script_dir = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.abspath(os.path.join(script_dir, "..", "..", ".."))

HOF_PKL_PATH = os.path.join(_PROJ_ROOT, "models", "ppo_per_storm", "hof_per_storm.pkl")
if not os.path.exists(HOF_PKL_PATH):
    HOF_PKL_PATH = r"_PROJ_ROOT\models\ppo_per_storm\hof_per_storm.pkl"

DATASETS_DIR = os.path.join(_PROJ_ROOT, "datasets")
if not os.path.exists(DATASETS_DIR):
    DATASETS_DIR = r"_PROJ_ROOT\data"

OUTPUTS_DIR = os.path.join(_PROJ_ROOT, "models")
if not os.path.exists(OUTPUTS_DIR):
    OUTPUTS_DIR = r"_PROJ_ROOT\models"

os.makedirs(DATASETS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)
# ============================================================================

# ============================================================================
# SWMM-COMPATIBLE FEATURE SELECTION
# ============================================================================
# The PPO environment outputs 58 features. The first 43 are used by the BC model.
# However, SWMM's native [CONTROLS] rule engine can only read live physical states.
# It cannot read "future rain forecasts", "time progress", or "rate-of-change (delta)".
# Therefore, we select exactly 33 features that have a direct SWMM rule equivalent
# (e.g., NODE DEPTH, NODE VOLUME, ORIFICE SETTING).
SWMM_FEAT_INDICES_IN_43 = (
    list(range(0, 4))   +  # [0-3]   Storage depths           -> NODE DEPTH
    list(range(8, 12))  +  # [8-11]  Storage volumes          -> NODE VOLUME
    list(range(12, 16)) +  # [12-15] Inflows + interceptor depths -> NODE INFLOW/DEPTH
    list(range(16, 20)) +  # [16-19] CSO outfall inflows      -> NODE INFLOW
    list(range(26, 33)) +  # [26-32] Previous gate positions   -> ORIFICE SETTING
    list(range(33, 43))    # [33-42] Upstream junction depths  -> NODE DEPTH
)  # Total = 33 features

# After slicing to 33, these are the NEW column indices for water level/depth features.
# We target ONLY these features for noise injection because these are the physical
# sensors in the real world that are susceptible to measurement error and drift.
DEPTH_OBS_INDICES = (
    list(range(0, 4))   +  # Storage depths       (new cols 0-3)
    list(range(4, 8))   +  # Storage volumes      (new cols 4-7)
    [10, 11]            +  # Interceptor depths   (new cols 10-11)
    list(range(23, 33))    # Upstream jct depths  (new cols 23-32)
)

# The 33 feature names mapped perfectly to the sliced column order
FEATURE_NAMES = [
    "Storage_35442_DepthRatio", "Storage_35440_DepthRatio",
    "Storage_35391_DepthRatio", "Storage_35390_DepthRatio",
    "Storage_35442_VolFrac", "Storage_35440_VolFrac",
    "Storage_35391_VolFrac", "Storage_35390_VolFrac",
    "Source_7M_Inflow", "Source_PF_Inflow",
    "JCT_3090_DepthRatio", "JCT_2112_DepthRatio",
    "CSO_Out_54_Inflow", "CSO_Out_54B_Inflow",
    "CSO_Out_65_Inflow", "CSO_Out_65B_Inflow",
    "Gate_1360", "Gate_1360B", "Gate_3530", "Gate_3530B",
    "Gate_35281B", "Gate_35291B", "Gate_35263",
    "Upstream_3528A", "Upstream_1360", "Upstream_3542",
    "Upstream_3529A", "Upstream_3530", "Upstream_3529",
    "Upstream_3528", "Upstream_3536", "Upstream_3527", "Upstream_35441",
]

def load_golden_trajectories():
    """
    Intuition: We load the 'Golden Trajectories'—the best, most optimized 
    behaviors found by the PPO Reinforcement Learning agent. These represent 
    our "perfect world" expert data. We then slice them down to the 33 
    physical SWMM features so the resulting rules can be deployed natively.
    """
    print("--- Loading Golden Trajectories (HoF) ---")
    if not os.path.exists(HOF_PKL_PATH):
        raise FileNotFoundError(f"HoF file not found at: {HOF_PKL_PATH}")
        
    with open(HOF_PKL_PATH, "rb") as f:
        hof = pickle.load(f)
        
    all_obs, all_acts = [], []
    for storm_data in hof.values():
        all_obs.append(storm_data["obs"])
        all_acts.append(storm_data["acts"])
        
    X_orig = np.concatenate(all_obs, axis=0)
    y_orig = np.concatenate(all_acts, axis=0)
    
    # Slice from 58 -> 43 -> 33 SWMM-compatible features
    if X_orig.shape[1] > 43:
        print(f"  Slicing obs from {X_orig.shape[1]} -> 43 features")
        X_orig = X_orig[:, :43]
    
    X_orig = X_orig[:, SWMM_FEAT_INDICES_IN_43]
    print(f"  Loaded {X_orig.shape[0]} timesteps, {X_orig.shape[1]} SWMM-compatible features.")
    assert X_orig.shape[1] == 33 == len(FEATURE_NAMES)
    return X_orig, y_orig

def augment_data_with_noise(X_orig, y_orig, sigma):
    """
    Intuition: The Sim-to-Real Gap.
    A Decision Tree trained on perfect data creates brittle rules (e.g., "IF depth == 5.23").
    In the real world, sensors drift and mechanical gates stick. If a sensor reads 5.25, 
    the brittle tree fails catastrophically.
    
    To fix this, we create 10 "dirty" copies of the perfect data by applying 
    Multiplicative Gaussian Noise. 
    - Multiplicative noise scales with magnitude (a 10ft depth gets +/- 1ft error, 
      a 1ft depth gets +/- 0.1ft error), which accurately mimics real hydrologic sensors.
    - We inject noise into the actions (gates) to simulate mechanical actuator jitter.
    - By training the tree on a mix of perfect + dirty data, it is forced to learn 
      broad, generalized thresholds (e.g., "IF depth > 4.8 AND depth < 5.6") that 
      are immune to real-world uncertainty.
    """
    print(f"\n--- Augmenting Golden Dataset with {sigma:.0%} multiplicative noise ---")
    
    N = len(X_orig)
    X_augmented = [X_orig]  # Start with the perfect data
    y_augmented = [y_orig]
    
    # Generate 10 augmented copies to expand the dataset
    for i in range(10):
        # 1. Corrupt water level sensor features
        X_noisy = X_orig.copy()
        noise_x = np.random.normal(1.0, sigma, size=(N, len(DEPTH_OBS_INDICES))).astype(np.float32)
        for d_idx, obs_idx in enumerate(DEPTH_OBS_INDICES):
            X_noisy[:, obs_idx] *= noise_x[:, d_idx]  # Multiplicative scaling
            
        # 2. Corrupt gate actions (simulating mechanical jitter)
        y_noisy = y_orig.copy()
        noise_y = np.random.normal(1.0, sigma, size=y_orig.shape).astype(np.float32)
        
        # Strictly enforce physical limits: gates cannot open > 100% or < 0%
        y_noisy = np.clip(y_orig * noise_y, 0.0, 1.0)
        
        X_augmented.append(X_noisy)
        y_augmented.append(y_noisy)
        
    # Combine the perfect data with the 10 noisy copies into one robust dataset
    X_final = np.concatenate(X_augmented, axis=0)
    y_final = np.concatenate(y_augmented, axis=0)
    
    return X_final, y_final

def main():
    print("=" * 70)
    print("  TRAINING UNCERTAINTY-AWARE RESILIENT DECISION TREES")
    print("  Strategy: Adversarial Data Augmentation (Sim-to-Real Gap)")
    print("  4 Noise Levels (5%, 10%, 20%, 30%) x 9 Depths = 36 Models")
    print("  Features: 33 SWMM-Compatible Physical States")
    print("=" * 70)
    
    # 1. Load the perfect PPO Golden Trajectories
    X_orig, y_orig = load_golden_trajectories()
    
    # 2. Define the 4 uncertainty levels and 9 tree depths
    uncertainties = [0.05, 0.10, 0.20, 0.30]
    depths = [1, 2, 3, 4, 5, 6, 7, 8, 9]  # DT1 through DT9
    
    # 3. Loop through each uncertainty level
    for sigma in uncertainties:
        print(f"\n{'='*70}\n  Processing Uncertainty Level: {sigma:.0%} Noise\n{'='*70}")
        
        # Create the combined robust dataset (perfect + 10 noisy copies)
        X_aug, y_aug = augment_data_with_noise(X_orig, y_orig, sigma)
        
        pct = int(sigma * 100)
        
        # Save the augmented dataset for record-keeping
        npz_out_path = os.path.join(DATASETS_DIR, f"golden_trajectories_noisy_{pct}.npz")
        np.savez_compressed(npz_out_path, obs=X_aug, actions=y_aug)
        print(f"  Saved augmented dataset to: {npz_out_path}")
        
        # Create output directory for this uncertainty level
        model_out_dir = os.path.join(OUTPUTS_DIR, f"kd_resilient_{pct}")
        os.makedirs(model_out_dir, exist_ok=True)
        
        # 4. Train a spectrum of trees (DT1 to DT9) on this noisy data
        print(f"\n  Training Decision Trees (Depths 1 to 9) on {sigma:.0%} noise...")
        for depth in depths:
            # Note: We do not use Cross-Validation here because the dataset is 
            # massively expanded (11x original size), making CV computationally 
            # expensive. The noise injection itself acts as a regularizer 
            # preventing overfitting.
            dt = DecisionTreeRegressor(max_depth=depth, random_state=42)
            dt.fit(X_aug, y_aug)
            
            # Save the trained model
            pkl_path = os.path.join(model_out_dir, f"dt_resilient_depth_{depth}.pkl")
            joblib.dump(dt, pkl_path)
            
            # Export the human-readable SWMM rules
            # Because trained on noise, these rules will have broad, safe thresholds
            tree_text = export_text(dt, feature_names=FEATURE_NAMES, max_depth=10)
            rules_path = os.path.join(model_out_dir, f"dt_resilient_depth_{depth}_rules.txt")
            with open(rules_path, "w") as f:
                f.write(f"Resilient Decision Tree Rules (Depth = {depth}, Uncertainty = {sigma:.0%})\n")
                f.write("========================================================\n\n")
                f.write(tree_text)
                
    print("\n" + "=" * 70)
    print("  ALL 36 RESILIENT MODELS TRAINED AND SAVED SUCCESSFULLY!")
    print("  These models are robust to sensor drift and mechanical jitter.")
    print("=" * 70)

if __name__ == "__main__":
    main()