import os
script_dir = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.abspath(os.path.join(script_dir, ..", "...", "...))
import os, sys, pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor, export_text, plot_tree
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

HOF_PKL   = r"_PROJ_ROOT\models\ppo_per_storm\hof_per_storm.pkl"
STORM_CSV = os.path.join(_PROJ_ROOT, "data", "150_storms_evaluation_final.csv")
OUT_DIR   = r"_PROJ_ROOT\models\Std_DT"
os.makedirs(OUT_DIR, exist_ok=True)

GATE_NAMES = ["1360", "1360_B", "3530", "3530_B", "35263"]
ACTIVE_GATE_INDICES = [0, 1, 2, 3, 6]  # The 5 active gates out of the 7 saved in HoF
N_TRAIN    = 120
N_TEST     = 30
DEPTHS     = list(range(1, 10))  # 9 DTs (Depth 1 to 9)
N_FOLDS    = 3

SWMM_FEAT_INDICES_IN_43 = (
    list(range(0, 4))   +  # [0-3]   Storage depths           
    list(range(8, 12))  +  # [8-11]  Storage volumes          
    list(range(12, 16)) +  # [12-15] Inflows + interceptor depths 
    list(range(16, 20)) +  # [16-19] CSO outfall inflows      
    list(range(26, 33)) +  # [26-32] Previous gate positions   
    list(range(33, 43))    # [33-42] Upstream junction depths  
)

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

def build_arrays(storm_list):
    obs_list, act_list, grp_list = [], [], []
    for g_idx, storm in enumerate(storm_list):
        d = hof[storm]
        obs = d["obs"]
        if obs.shape[1] > 43:
            obs = obs[:, :43]
        obs_swmm = obs[:, SWMM_FEAT_INDICES_IN_43]          # Slice to 33 SWMM features
        
        acts = d["acts"]
        if acts.shape[1] == 7:
            acts = acts[:, ACTIVE_GATE_INDICES]            # Slice to 5 active gates if 7
        
        obs_list.append(obs_swmm)
        act_list.append(acts)
        grp_list.extend([g_idx] * len(d["obs"]))
    X = np.concatenate(obs_list, axis=0)
    y = np.concatenate(act_list, axis=0)
    g = np.array(grp_list)
    return X, y, g


print("=" * 65)
print("  DT Training on PPO Per-Storm HoF Transitions")
print("=" * 65)

# ── Load HoF ──────────────────────────────────────────────────────────────
with open(HOF_PKL, "rb") as f:
    hof = pickle.load(f)
print(f"\n  HoF loaded: {len(hof)} storms")

# Sort storms easiest -> hardest
df_storms = pd.read_csv(STORM_CSV)
df_storms["rbc_mft3"] = df_storms["rbc_cso"] / 1e6
sorted_storms = df_storms.sort_values("rbc_mft3")["storm"].tolist()
sorted_storms = [s for s in sorted_storms if s in hof]   # keep only those in HoF

# Dynamic train/test split based on available HoF storms
n_total = len(sorted_storms)
n_train = max(1, int(n_total * 0.8)) if n_total > 1 else n_total
n_test  = max(0, n_total - n_train)

train_storms = sorted_storms[:n_train]
test_storms  = sorted_storms[n_train:] if n_test > 0 else sorted_storms
print(f"  Ordered storms: {n_total}")
print(f"  Train storms  : {len(train_storms)}  |  Test storms: {len(test_storms)}")

# Build arrays with storm-level group labels, slicing to 33 SWMM features and 5 active gates
def build_arrays(storm_list):
    obs_list, act_list, grp_list = [], [], []
    for g_idx, storm in enumerate(storm_list):
        d = hof[storm]
        obs = d["obs"]
        if obs.shape[1] > 43:
            obs = obs[:, :43]
        obs_swmm = obs[:, SWMM_FEAT_INDICES_IN_43]          # Slice to 33 SWMM features
        
        acts = d["acts"]
        if acts.shape[1] == 7:
            acts = acts[:, ACTIVE_GATE_INDICES]            # Slice to 5 active gates if 7
        
        obs_list.append(obs_swmm)
        act_list.append(acts)
        grp_list.extend([g_idx] * len(d["obs"]))
    X = np.concatenate(obs_list, axis=0)
    y = np.concatenate(act_list, axis=0)
    g = np.array(grp_list)
    return X, y, g

X_train, y_train, groups_train = build_arrays(train_storms)
X_test,  y_test,  _            = build_arrays(test_storms)

print(f"\n  X_train: {X_train.shape}  y_train: {y_train.shape}")
print(f"  X_test : {X_test.shape}   y_test : {y_test.shape}")

# ── 3-Fold CV across depths ────────────────────────────────────────────────
print("\n  Running 3-fold cross-validation (storm-level groups)...")
gkf = GroupKFold(n_splits=N_FOLDS)

cv_results = []
for depth in DEPTHS:
    dt = DecisionTreeRegressor(max_depth=depth, random_state=42)
    scores = cross_validate(
        dt, X_train, y_train,
        groups=groups_train,
        cv=gkf,
        scoring=["neg_mean_squared_error", "neg_mean_absolute_error", "r2"],
        return_train_score=True,
    )
    cv_results.append({
        "depth":          depth,
        "cv_mse":         -scores["test_neg_mean_squared_error"].mean(),
        "cv_mse_std":     scores["test_neg_mean_squared_error"].std(),
        "cv_mae":         -scores["test_neg_mean_absolute_error"].mean(),
        "cv_r2":          scores["test_r2"].mean(),
        "cv_r2_std":      scores["test_r2"].std(),
        "train_mse":      -scores["train_neg_mean_squared_error"].mean(),
        "train_r2":       scores["train_r2"].mean(),
    })
    print(f"    Depth {depth:>2} | CV MSE={cv_results[-1]['cv_mse']:.4f}"
          f"  MAE={cv_results[-1]['cv_mae']:.4f}  R2={cv_results[-1]['cv_r2']:.4f}")

df_cv = pd.DataFrame(cv_results)
df_cv.to_csv(os.path.join(OUT_DIR, "dt_hof_cv_results.csv"), index=False)

# Best depth by CV R2
best_depth = int(df_cv.loc[df_cv["cv_r2"].idxmax(), "depth"])
print(f"\n  Best depth by CV R2: {best_depth}")

# ── Train final model on all 120 training storms ──────────────────────────
print(f"\n  Training final DT (depth={best_depth}) on all {N_TRAIN} storms...")
dt_final = DecisionTreeRegressor(max_depth=best_depth, random_state=42)
dt_final.fit(X_train, y_train)

# ── Test set evaluation ────────────────────────────────────────────────────
y_pred = dt_final.predict(X_test)

print("\n  === TEST SET RESULTS ===")
print(f"  {'Gate':<12}  {'MSE':>8}  {'MAE':>8}  {'R2':>8}")
print("  " + "-" * 42)
gate_rows = []
for i, g in enumerate(GATE_NAMES):
    mse = mean_squared_error(y_test[:, i], y_pred[:, i])
    mae = mean_absolute_error(y_test[:, i], y_pred[:, i])
    r2  = r2_score(y_test[:, i], y_pred[:, i])
    gate_rows.append({"gate": g, "mse": mse, "mae": mae, "r2": r2})
    print(f"  {g:<12}  {mse:>8.4f}  {mae:>8.4f}  {r2:>8.4f}")

mse_all = mean_squared_error(y_test, y_pred)
mae_all = mean_absolute_error(y_test, y_pred)
r2_all  = r2_score(y_test, y_pred)
print("  " + "-" * 42)
print(f"  {'OVERALL':<12}  {mse_all:>8.4f}  {mae_all:>8.4f}  {r2_all:>8.4f}")

df_gate = pd.DataFrame(gate_rows)
df_gate.to_csv(os.path.join(OUT_DIR, "dt_hof_test_per_gate.csv"), index=False)

# Also train + evaluate for all depths on test set
test_rows = []
for depth in DEPTHS:
    dt_d = DecisionTreeRegressor(max_depth=depth, random_state=42)
    dt_d.fit(X_train, y_train)
    yp   = dt_d.predict(X_test)
    test_rows.append({
        "depth": depth,
        "test_mse": mean_squared_error(y_test, yp),
        "test_mae": mean_absolute_error(y_test, yp),
        "test_r2":  r2_score(y_test, yp),
    })
df_test = pd.DataFrame(test_rows)
df_test.to_csv(os.path.join(OUT_DIR, "dt_hof_test_all_depths.csv"), index=False)

# ── Save ALL Models & Rules (Depths 1 through 9) ──────────────────────────
print("\n  Saving Common Decision Tree models and rules...")

for depth in DEPTHS:

    # Train ONE multi-output decision tree
    dt_d = DecisionTreeRegressor(max_depth=depth, random_state=42)
    dt_d.fit(X_train, y_train)

    # Save model
    model_path = os.path.join(OUT_DIR, f"dt_hof_depth_{depth}.pkl")
    with open(model_path, "wb") as f:
        pickle.dump({
            "model": dt_d,
            "gate_names": GATE_NAMES,
            "depth": depth,
            "n_train_storms": len(train_storms),
            "n_test_storms": len(test_storms)
        }, f)

    # Save rule text
    rules_path = os.path.join(OUT_DIR, f"dt_hof_depth_{depth}_rules.txt")
    with open(rules_path, "w") as f:

        f.write(f"Common Decision Tree Rules (Depth = {depth})\n")
        f.write("=" * 70 + "\n\n")

        f.write(
            export_text(
                dt_d,
                feature_names=FEATURE_NAMES,
                decimals=2
            )
        )

print(f"Saved all common-tree models and rule files to: {OUT_DIR}")

# ── Plots ─────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle(f"DT on PPO HoF -- {N_TRAIN} train / {N_TEST} test storms",
             fontsize=13, fontweight="bold")

# CV curves
ax = axes[0]
ax.plot(df_cv["depth"], df_cv["cv_r2"], "o-", color="steelblue",
        linewidth=2, label="CV R2")
ax.fill_between(df_cv["depth"],
                df_cv["cv_r2"] - df_cv["cv_r2_std"],
                df_cv["cv_r2"] + df_cv["cv_r2_std"],
                alpha=0.2, color="steelblue")
ax.plot(df_cv["depth"], df_cv["train_r2"], "s--", color="tomato",
        linewidth=1.5, label="Train R2")
ax.plot(df_test["depth"], df_test["test_r2"], "^-", color="seagreen",
        linewidth=2, label="Test R2")
ax.axvline(best_depth, color="gold", linestyle=":", linewidth=2,
           label=f"Best depth={best_depth}")
ax.set_xlabel("Max Depth"); ax.set_ylabel("R2 Score")
ax.set_title("3-Fold CV vs Test R2 across Depths")
ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

# MSE curves
ax = axes[1]
ax.plot(df_cv["depth"], df_cv["cv_mse"], "o-", color="steelblue",
        linewidth=2, label="CV MSE")
ax.plot(df_test["depth"], df_test["test_mse"], "^-", color="seagreen",
        linewidth=2, label="Test MSE")
ax.axvline(best_depth, color="gold", linestyle=":", linewidth=2)
ax.set_xlabel("Max Depth"); ax.set_ylabel("MSE")
ax.set_title("MSE across Depths")
ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

# Per-gate R2 bar (best model)
ax = axes[2]
ax.bar(GATE_NAMES, df_gate["r2"],
       color=["steelblue","cornflowerblue","seagreen","mediumseagreen","gold"],
       alpha=0.85, edgecolor="white")
for i, r in enumerate(df_gate["r2"]):
    ax.text(i, r+0.01, f"{r:.3f}", ha="center", fontsize=9, fontweight="bold")
ax.axhline(r2_all, color="tomato", linestyle="--", linewidth=1.5,
           label=f"Overall R2={r2_all:.3f}")
ax.set_title(f"Per-Gate R2 (depth={best_depth}, test set)")
ax.set_ylabel("R2 Score"); ax.set_ylim(0, 1.05)
ax.legend(fontsize=8); ax.grid(True, axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "dt_hof_results.png"), dpi=180, bbox_inches="tight")
plt.close()

# ── Common Decision Tree visualization (depth = best_depth) ───────────────────
fig, ax = plt.subplots(figsize=(24, 12))

plot_tree(
    dt_final,
    ax=ax,
    feature_names=FEATURE_NAMES,
    filled=True,
    rounded=True,
    impurity=False,
    fontsize=8,
    max_depth=4      # Change or remove to show the full tree
)

ax.set_title(
    f"Common Multi-Output Decision Tree (Depth={best_depth})",
    fontsize=14,
    fontweight="bold"
)

plt.tight_layout()
plt.savefig(
    os.path.join(OUT_DIR, f"dt_hof_depth_{best_depth}_common_tree.png"),
    dpi=200,
    bbox_inches="tight"
)
plt.close()

print("  Common tree visualization saved.")

print()
print("=" * 65)
print("  SUMMARY")
print("=" * 65)
print(f"  Best depth (CV)  : {best_depth}")
print(f"  Test R2 overall  : {r2_all:.4f}")
print(f"  Test MSE overall : {mse_all:.4f}")
print(f"  Test MAE overall : {mae_all:.4f}")
print(f"  Output dir       : {OUT_DIR}")
print("=" * 65)