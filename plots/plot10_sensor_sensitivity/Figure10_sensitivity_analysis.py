import os
script_dir = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.abspath(os.path.join(script_dir, ..", "...", "...))
import os
import json
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================================
# PATHS
# ============================================================================
RAW_CSV  = r"_PROJ_ROOT\outputs\dt_sensitivity_all_30storms_raw_results.csv"
RBC_JSON = os.path.join(_PROJ_ROOT, "data", "rbc_baselines.json")
OUT_DIR  = r"_PROJ_ROOT\plots\plot10_sensor_sensitivity\plot10_sensor_sensitivity"
CSV_OUT  = r"_PROJ_ROOT\outputs\dt_sensitivity_all_30storms_grouped_means.csv"

os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================================
# 1. DATA VERIFICATION & LOADING
# ============================================================================

if not os.path.exists(RAW_CSV):
    raise FileNotFoundError(f"Error: {RAW_CSV} not found! Run the 30-storm evaluation script first.")

df = pd.read_csv(RAW_CSV)
with open(RBC_JSON, "r") as f:
    rbc_baselines = json.load(f)
    
rbc_map = {k: (v.get("cso", 0) + v.get("flood", 0)) for k, v in rbc_baselines.items()}
df["rbc_overflow"] = df["Storm"].map(rbc_map)
df["overflow_ratio"] = df["CSO_Noisy"] / df["rbc_overflow"]

# Group by Depth, Noise Level (Sigma), and Model Type to get the 30-storm average
grouped = df.groupby(["Depth", "Sigma", "Model"])[["Gate_Change_Pct", "overflow_ratio"]].mean().reset_index()
grouped.to_csv(CSV_OUT, index=False)
print(f"[SUCCESS] Grouped 30-storm means saved to:\n  {CSV_OUT}\n")

# ============================================================================
# 2. STRUCTURAL TYPOGRAPHY STYLING
# ============================================================================
plt.rcParams.update({
    "font.family":       "serif",
    "font.serif":        ["Times New Roman", "DejaVu Serif"],
    "font.size":         14,
    "axes.labelsize":    15,
    "axes.titlesize":    15,
    "axes.titleweight":  "bold",
    "xtick.labelsize":   12,
    "ytick.labelsize":   12,
    "legend.fontsize":   13,
    "figure.dpi":        120,    
    "savefig.dpi":       300,
})

COLOR_STD = "#C0392B"  # Primary Standard DT theme (Red)
COLOR_UT  = "#2980B9"  # Resilient / Uncertainty Trained theme (Blue)
COLOR_RBC = "#000000"  # Black reference baseline

fig, axes = plt.subplots(3, 3, figsize=(16, 16), sharey=True)
axes = axes.flatten()

depths = list(range(1, 10))
sigmas = [0.05, 0.10, 0.20, 0.30]
alphabet = ["a", "b", "c", "d", "e", "f", "g", "h", "i"]

# ============================================================================
# 3. RENDER 3x3 MATRIX GRID
# ============================================================================

for idx, depth in enumerate(depths):
    ax = axes[idx]
    ax.grid(True, linestyle=":", alpha=0.2, linewidth=0.6, zorder=1)
    ax.set_box_aspect(1)
    
    # Filter data for this specific tree depth
    df_d = grouped[grouped["Depth"] == depth]
    df_std = df_d[df_d["Model"] == "Standard"].sort_values("Sigma")
    df_res = df_d[df_d["Model"] == "Resilient"].sort_values("Sigma")
    
    # Plot connecting lines to show the trend across noise levels
    ax.plot(df_std["Gate_Change_Pct"], df_std["overflow_ratio"], color=COLOR_STD, 
            linestyle="-", linewidth=1.5, alpha=0.5, zorder=2)
    ax.plot(df_res["Gate_Change_Pct"], df_res["overflow_ratio"], color=COLOR_UT, 
            linestyle="--", linewidth=1.5, alpha=0.5, zorder=2)
    
    # Plot the actual data points
    ax.scatter(df_std["Gate_Change_Pct"], df_std["overflow_ratio"], color=COLOR_STD, 
               s=65, zorder=4, edgecolor="darkred", label="Standard DT")
    ax.scatter(df_res["Gate_Change_Pct"], df_res["overflow_ratio"], color=COLOR_UT, 
               s=65, zorder=4, edgecolor="darkblue", marker="s", label="Uncertainty Trained DT")
    
    # Draw arrows mapping the improvement from Standard -> Uncertainty Trained
    for sigma in sigmas:
        row_std = df_std[df_std["Sigma"] == sigma]
        row_res = df_res[df_res["Sigma"] == sigma]
        
        if row_std.empty or row_res.empty:
            continue
            
        x_std, y_std = row_std.iloc[0]["Gate_Change_Pct"], row_std.iloc[0]["overflow_ratio"]
        x_res, y_res = row_res.iloc[0]["Gate_Change_Pct"], row_res.iloc[0]["overflow_ratio"]
        
        dist = np.hypot(x_std - x_res, y_std - y_res)
        if dist > 1e-4:
            ax.annotate("", xy=(x_res, y_res), xytext=(x_std, y_std),
                        arrowprops=dict(arrowstyle="->", color="dimgray", lw=1.3, ls="-",
                                        shrinkA=5, shrinkB=5, connectionstyle="arc3,rad=-0.1"),
                        zorder=3)
        
        # Cleanly label the noise level (σ) near the data points
        pct_str = f"{int(sigma*100)}%"
        offset_y = 0.003 if y_std > y_res else -0.003
        ax.text(x_std, y_std + offset_y, pct_str, fontsize=12, fontweight="bold", 
                color="#2D3748", ha="center", va="bottom" if offset_y > 0 else "top", zorder=5)
        
    # Panel label (a, b, c, etc.)
    panel_text = f"{alphabet[idx]})"
    ax.text(0.04, 0.94, panel_text, transform=ax.transAxes, color="#1A1A1A",
            fontsize=18, fontweight="bold", ha="left", va="top", zorder=6)
    
    # Format X-axis to show percentages
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda val, _: f'{val:.1f}%' if val < 2.0 else f'{val:.0f}%'))
    
    # Dynamically set X-axis limits based on data spread
    max_x = max(df_std["Gate_Change_Pct"].max(), df_res["Gate_Change_Pct"].max())
    if max_x < 0.1:
        ax.set_xlim(-0.5, 4.0)
    else:
        ax.set_xlim(-0.08 * max_x, max_x * 1.15)
        
    # Set Y-axis limits. y=1.0 is the RBC baseline threshold.
    ax.set_ylim(0.92, 1.04)
    ax.axhline(1.0, color=COLOR_RBC, linestyle=":", linewidth=1.8, alpha=1.0, zorder=5)
    
    # Contextual labels inside the plot
    ax.text(0.97, 0.95, "RBC better", transform=ax.transAxes, color=COLOR_STD, 
            fontsize=13, fontstyle="italic", fontweight="bold", ha="right", va="top", zorder=6)
    ax.text(0.97, 0.05, "Strategy better", transform=ax.transAxes, color=COLOR_UT, 
            fontsize=13, fontstyle="italic", fontweight="bold", ha="right", va="bottom", zorder=6)
    
    # Solid frame borders for academic look
    for spine in ["top", "right", "bottom", "left"]:
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_color("#2C3E50")
        ax.spines[spine].set_linewidth(1.2)
        
    # Axis labels (only on edge panels to avoid clutter)
    if idx % 3 == 0:  # First column
        ax.set_ylabel("CSO Overflow Ratio (Strategy / RBC)", fontsize=16, labelpad=8)
    if idx >= 6:      # Bottom row
        ax.set_xlabel("Gate Setting Change Frequency (%)", fontsize=16, labelpad=8)
        
    # Add legend only to the very first panel
    if idx == 0:
        ax.text(3.8, 1.002, "RBC Baseline", color=COLOR_RBC, fontsize=13, fontweight="bold", ha="right", va="bottom")
        ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=14)

plt.tight_layout()

# ============================================================================
# 4. SAVE AND DISTRIBUTE
# ============================================================================
png_path = os.path.join(OUT_DIR, "dt_performance_vs_stability_all_30storms.png")
pdf_path = os.path.join(OUT_DIR, "dt_performance_vs_stability_all_30storms.pdf")

plt.savefig(png_path, dpi=300, bbox_inches="tight")
plt.savefig(pdf_path, bbox_inches="tight")
print(f"Generated visual figures:\n  - {png_path}\n  - {pdf_path}")

# Copy to artifacts directory if it exists
if os.path.exists(ART_DIR):
    artifact_png = os.path.join(ART_DIR, "dt_performance_vs_stability_all.png")
    shutil.copy(png_path, artifact_png)
    print(f"Copied figure asset directly to local system path:\n  {artifact_png}")

plt.close()