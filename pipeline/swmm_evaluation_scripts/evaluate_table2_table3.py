import os
import sys
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

# Ensure PyTorch operations are on CPU if no GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Architecture for loading BC-FTT ---
class FeatureTokenizer(nn.Module):
    def __init__(self, n_features, d_token):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_features, d_token))
        self.bias   = nn.Parameter(torch.empty(n_features, d_token))
    def forward(self, x):
        return x.unsqueeze(-1) * self.weight[None] + self.bias[None]

class BCResilientFTT(nn.Module):
    def __init__(self, n_features=43, n_outputs=5, d_token=64, n_heads=4, n_layers=3, d_ff=128, dropout=0.1):
        super().__init__()
        self.tokenizer = FeatureTokenizer(n_features, d_token)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_token))
        enc = nn.TransformerEncoderLayer(d_model=d_token, nhead=n_heads, dim_feedforward=d_ff, dropout=dropout, batch_first=True, activation="gelu")
        self.transformer = nn.TransformerEncoder(enc, num_layers=n_layers)
        
        # Removed nn.Sigmoid() from here to avoid classification connotations
        self.head = nn.Sequential(
            nn.LayerNorm(d_token), 
            nn.Linear(d_token, d_ff), 
            nn.GELU(), 
            nn.Dropout(dropout), 
            nn.Linear(d_ff, n_outputs)
        )
        
    def forward(self, x):
        tokens = self.tokenizer(x)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        out = self.transformer(torch.cat([cls, tokens], dim=1))
        out = self.head(out[:, 0])
        
        # Continuous prediction strictly bounded between 0 and 1 inclusive
        # Using clamp allows the model to hit exact 0.0 and 1.0 values
        return torch.clamp(out, min=0.0, max=1.0)

script_dir = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.abspath(os.path.join(script_dir, "..", ".."))

# Paths
ROOT = _PROJ_ROOT
STORM_CSV = os.path.join(_PROJ_ROOT, "data", "150_storms_evaluation_final.csv")
if not os.path.exists(STORM_CSV):
    STORM_CSV = os.path.join(_PROJ_ROOT, "data", "150_storms_evaluation.csv")

RAINFALL_CSV = os.path.join(_PROJ_ROOT, "data", "unified_precipitation.csv")

EXPERT_NPZ = os.path.join(_PROJ_ROOT, "data", "expert_transitions.npz")

BC_PKL = os.path.join(_PROJ_ROOT, "models", "bc_ftt", "bc_ftt.pkl")
if not os.path.exists(BC_PKL):
    BC_PKL = os.path.join(_PROJ_ROOT, "models", "bc_ftt.pkl")

HOF_PKL = os.path.join(_PROJ_ROOT, "models", "ppo_per_storm", "hof_per_storm.pkl")

GATE_NAMES = ["1360", "1360_B", "3530", "3530_B", "35263"]

def evaluate_metrics(y_true, y_pred, name=""):
    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    r2  = r2_score(y_true, y_pred)
    # print(f"  [{name}] MSE: {mse:.4f} | MAE: {mae:.4f} | R2: {r2:.4f}")
    return mse, mae, r2

def main():
    print("=" * 80)
    print("  TABLE 2 & 3 GENERATOR: Model Fidelity Evaluation")
    print("  BC-FTT compared against RBC (expert_transitions.npz)")
    print("  DT compared against PPO (hof_per_storm.pkl)")
    print("  Data Split: 120 Train / 30 Test (using severity sorting, 3-fold CV on train)")
    print("=" * 80)

    # 1. Determine Storm Split
    df_storms = pd.read_csv(STORM_CSV)
    df_storms["rbc_mft3"] = df_storms["rbc_cso"] / 1e6
    sorted_storms = df_storms.sort_values("rbc_mft3")["storm"].tolist()
    
    train_storms = sorted_storms[:120]
    test_storms = sorted_storms[120:]
    
    print(f"\n[1] Storm Split loaded: 120 Train, 30 Test.")

    # 2. Evaluate BC-FTT
    print("\n[2] Evaluating BC-FTT vs RBC Expert Data...")
    if not os.path.exists(EXPERT_NPZ) or not os.path.exists(BC_PKL):
        print(f"  Missing files for BC-FTT evaluation:\n  {EXPERT_NPZ}\n  {BC_PKL}")
    else:
        # Load BC-FTT
        with open(BC_PKL, "rb") as f:
            bundle = pickle.load(f)
        bc_model = BCResilientFTT(**bundle["arch"]).to(device)
        bc_model.load_state_dict(bundle["model_state"])
        bc_model.eval()
        
        scaler_mean = bundle["scaler_mean"]
        scaler_scale = bundle["scaler_scale"]

        data = np.load(EXPERT_NPZ)
        X_full = data["obs"]
        Y_full = data["positions"][:, [0, 1, 2, 3, 6]]  # Active 5 gates

        rain_df = pd.read_csv(RAINFALL_CSV, index_col=0)
        ordered_storms = rain_df.columns.tolist()
        chunk_size = len(X_full) // len(ordered_storms)
        
        # Partition data by storm chunks
        X_train_list, y_train_list, X_test_list, y_test_list = [], [], [], []
        train_storm_groups = [] # For 3-fold CV
        
        for i, storm in enumerate(ordered_storms):
            start = i * chunk_size
            end = (i + 1) * chunk_size if i < len(ordered_storms) - 1 else len(X_full)
            x_chunk = X_full[start:end]
            y_chunk = Y_full[start:end]
            
            if storm in train_storms:
                X_train_list.append(x_chunk)
                y_train_list.append(y_chunk)
                train_storm_groups.extend([storm] * len(x_chunk))
            else:
                X_test_list.append(x_chunk)
                y_test_list.append(y_chunk)
                
        X_train_bc = np.vstack(X_train_list)
        y_train_bc = np.vstack(y_train_list)
        X_test_bc = np.vstack(X_test_list)
        y_test_bc = np.vstack(y_test_list)
        train_storm_groups = np.array(train_storm_groups)

        def predict_bc(X):
            if X.shape[1] > 43:
                X = X[:, :43]
            X_sc = (X - scaler_mean) / (scaler_scale + 1e-8)
            with torch.no_grad():
                return bc_model(torch.tensor(X_sc, dtype=torch.float32).to(device)).cpu().numpy()

        y_pred_train_bc = predict_bc(X_train_bc)
        y_pred_test_bc = predict_bc(X_test_bc)

        bc_train_mse, bc_train_mae, bc_train_r2 = evaluate_metrics(y_train_bc, y_pred_train_bc)
        bc_test_mse, bc_test_mae, bc_test_r2 = evaluate_metrics(y_test_bc, y_pred_test_bc)

        # 3-Fold CV on the 120 train storms
        kf = KFold(n_splits=3, shuffle=True, random_state=42)
        bc_cv_r2, bc_cv_mae = [], []
        for fold, (train_idx, val_idx) in enumerate(kf.split(train_storms)):
            val_storms_fold = set(np.array(train_storms)[val_idx])
            val_mask = np.isin(train_storm_groups, list(val_storms_fold))
            
            x_val_fold = X_train_bc[val_mask]
            y_val_fold = y_train_bc[val_mask]
            
            y_pred_fold = predict_bc(x_val_fold)
            _, mae, r2 = evaluate_metrics(y_val_fold, y_pred_fold)
            bc_cv_r2.append(r2)
            bc_cv_mae.append(mae)

        print("\n  ** Table 2: BC-FTT Performance **")
        print(f"  Train (120 storms) - R2: {bc_train_r2:.4f} | MAE: {bc_train_mae:.4f}")
        print(f"  3-Fold CV (Train)  - R2: {np.mean(bc_cv_r2):.4f} | MAE: {np.mean(bc_cv_mae):.4f}")
        print(f"  Test (30 storms)   - R2: {bc_test_r2:.4f} | MAE: {bc_test_mae:.4f}")

        print("\n  ** Table 3: BC-FTT Gate-wise Test Fidelity **")
        for i, gate in enumerate(GATE_NAMES):
            r2 = r2_score(y_test_bc[:, i], y_pred_test_bc[:, i])
            print(f"  Gate {gate:<8}: Test R2 = {r2:.4f}")

    # 3. Evaluate Decision Trees vs PPO HoF
    print("\n[3] Evaluating Decision Trees vs PPO Golden Trajectories...")
    if not os.path.exists(HOF_PKL):
        print(f"  Missing file for DT evaluation: {HOF_PKL}")
    else:
        with open(HOF_PKL, "rb") as f:
            hof = pickle.load(f)
            
        def extract_hof(storm_list):
            X_list, y_list, g_list = [], [], []
            for s in storm_list:
                if s in hof:
                    obs = hof[s]["obs"]
                    acts = hof[s]["acts"]
                    X_list.append(obs)
                    y_list.append(acts)
                    g_list.extend([s] * len(obs))
            return np.vstack(X_list), np.vstack(y_list), np.array(g_list)
            
        X_train_dt, y_train_dt, groups_train_dt = extract_hof(train_storms)
        X_test_dt, y_test_dt, _ = extract_hof(test_storms)
        
        print("\n  ** Table 2: Decision Tree Performance **")
        print(f"  Depth | Train R2 | CV R2   | CV MAE  | Test R2 | Test MAE")
        print("-" * 65)
        for depth in range(1, 10):
            dt = DecisionTreeRegressor(max_depth=depth, random_state=42)
            dt.fit(X_train_dt, y_train_dt)
            
            y_pred_train = dt.predict(X_train_dt)
            y_pred_test = dt.predict(X_test_dt)
            
            _, _, train_r2 = evaluate_metrics(y_train_dt, y_pred_train)
            _, test_mae, test_r2 = evaluate_metrics(y_test_dt, y_pred_test)
            
            # 3-Fold CV (Storm level)
            kf = KFold(n_splits=3, shuffle=True, random_state=42)
            cv_r2, cv_mae = [], []
            for train_idx, val_idx in kf.split(train_storms):
                val_storms_fold = set(np.array(train_storms)[val_idx])
                val_mask = np.isin(groups_train_dt, list(val_storms_fold))
                train_mask = ~val_mask
                
                dt_cv = DecisionTreeRegressor(max_depth=depth, random_state=42)
                dt_cv.fit(X_train_dt[train_mask], y_train_dt[train_mask])
                pred_val = dt_cv.predict(X_train_dt[val_mask])
                _, m, r = evaluate_metrics(y_train_dt[val_mask], pred_val)
                cv_r2.append(r)
                cv_mae.append(m)
                
            print(f"  DT-{depth:<3} | {train_r2:.4f}   | {np.mean(cv_r2):.4f}  | {np.mean(cv_mae):.4f}  | {test_r2:.4f}  | {test_mae:.4f}")

if __name__ == "__main__":
    main()