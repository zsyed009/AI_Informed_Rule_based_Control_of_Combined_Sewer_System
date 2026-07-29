"""
Behavioral Cloning: Train FT-Transformer on Expert Data
=========================================================
"""
import os, sys, math, pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

script_dir = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.abspath(os.path.join(script_dir, "..", "..", ".."))

DATA_PATH = os.path.join(_PROJ_ROOT, "data", "expert_transitions.npz")
OUT_DIR   = os.path.join(_PROJ_ROOT, "models", "bc_ftt")
os.makedirs(OUT_DIR, exist_ok=True)

class ExpertDataset(Dataset):
    def __init__(self, X, Y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.Y = torch.tensor(Y, dtype=torch.float32)
    def __len__(self): return len(self.X)
    def __getitem__(self, idx): return self.X[idx], self.Y[idx]

class FeatureTokenizer(nn.Module):
    def __init__(self, n_features: int, d_token: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_features, d_token))
        self.bias   = nn.Parameter(torch.empty(n_features, d_token))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        nn.init.zeros_(self.bias)
    def forward(self, x):
        return x.unsqueeze(-1) * self.weight[None] + self.bias[None]

class BCResilientFTT(nn.Module):
    def __init__(self, n_features=43, n_outputs=5, d_token=64, n_heads=4,
                 n_layers=3, d_ff=128, dropout=0.1):
        super().__init__()
        self.tokenizer = FeatureTokenizer(n_features, d_token)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_token))
        enc_layer = nn.TransformerEncoderLayer(d_model=d_token, nhead=n_heads,
                                               dim_feedforward=d_ff, dropout=dropout,
                                               batch_first=True, activation="gelu")
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        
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
        return torch.clamp(out, min=0.0, max=1.0)

def main():
    print("=" * 60)
    print("  BC-FTT: Continuous Cloning of RBC Expert")
    print("  120 Train Storms / 30 Validation Storms (Severity-based)")
    print("=" * 60)
    
    data = np.load(DATA_PATH)
    X_full = data["obs"]
    Y_full = data["positions"]  # 7 gates
    
    # Select active 5 gates: [1360, 1360_B, 3530, 3530_B, 35263]
    active_indices = [0, 1, 2, 3, 6]
    Y_5d = Y_full[:, active_indices]
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_full)
    
    # --- Storm-level train/val split (120/30) ---
    import pandas as pd
    STORM_CSV = os.path.join(_PROJ_ROOT, "data", "precomputed", "150_storms_evaluation.csv")
    if not os.path.exists(STORM_CSV):
        STORM_CSV = os.path.join(_PROJ_ROOT, "data", "150_storms_evaluation_final.csv")
        
    RAINFALL_CSV = os.path.join(_PROJ_ROOT, "data", "unified_precipitation.csv")
    
    df_storms = pd.read_csv(STORM_CSV)
    df_storms["rbc_mft3"] = df_storms["rbc_cso"] / 1e6
    sorted_storms = df_storms.sort_values("rbc_mft3")["storm"].tolist()
    train_storms = set(sorted_storms[:120])
    
    rain_df = pd.read_csv(RAINFALL_CSV, index_col=0)
    ordered_storms = rain_df.columns.tolist()
    
    chunk_size = len(X_full) // len(ordered_storms)
    X_train_list, y_train_list = [], []
    X_val_list, y_val_list = [], []
    
    for i, storm_id in enumerate(ordered_storms):
        start_idx = i * chunk_size
        end_idx = (i + 1) * chunk_size if i < len(ordered_storms) - 1 else len(X_full)
        
        if storm_id in train_storms:
            X_train_list.append(X_scaled[start_idx:end_idx])
            y_train_list.append(Y_5d[start_idx:end_idx])
        else:
            X_val_list.append(X_scaled[start_idx:end_idx])
            y_val_list.append(Y_5d[start_idx:end_idx])
            
    X_train = np.vstack(X_train_list)
    y_train = np.vstack(y_train_list)
    X_val = np.vstack(X_val_list)
    y_val = np.vstack(y_val_list)
    # --------------------------------------------
    
    train_loader = DataLoader(ExpertDataset(X_train, y_train), batch_size=256, shuffle=True)
    val_loader   = DataLoader(ExpertDataset(X_val, y_val), batch_size=256, shuffle=False)
    
    model = BCResilientFTT(n_features=X_full.shape[1], n_outputs=5)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)
    criterion = nn.MSELoss()
    
    best_val_loss = float("inf")
    best_state = None
    
    print(f"Training on {len(X_train)} samples, validating on {len(X_val)} samples.")
    print(f"Device: {device}")
    
    for epoch in range(1, 101):
        model.train()
        train_loss = 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * bx.size(0)
            
        scheduler.step()
        train_loss /= len(train_loader.dataset)
        
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                pred = model(bx)
                val_loss += criterion(pred, by).item() * bx.size(0)
        val_loss /= len(val_loader.dataset)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            
        if epoch % 10 == 0:
            print(f"  Epoch {epoch:>3}/100 | Train MSE: {train_loss:.5f} | Val MSE: {val_loss:.5f}")
            
    print(f"\nTraining complete. Best Val MSE: {best_val_loss:.5f}")
    
    bundle = {
        "scaler_mean": scaler.mean_,
        "scaler_scale": scaler.scale_,
        "arch": {
            "n_features": X_full.shape[1],
            "n_outputs": 5,
            "d_token": 64,
            "n_heads": 4,
            "n_layers": 3,
            "d_ff": 128,
            "dropout": 0.1
        },
        "model_state": best_state
    }
    
    bundle_path = os.path.join(OUT_DIR, "bc_ftt.pkl")
    with open(bundle_path, "wb") as f:
        pickle.dump(bundle, f)
    print(f"Saved BC-FTT bundle to: {bundle_path}")

if __name__ == "__main__":
    main()