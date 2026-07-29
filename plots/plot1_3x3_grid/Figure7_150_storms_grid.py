import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# Set global font family to Times New Roman
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman"] + plt.rcParams["font.serif"]

script_dir = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.abspath(os.path.join(script_dir, "..", ".."))

# ------------------------------------------------------------------
# Load data
# ------------------------------------------------------------------
csv_path = os.path.join(_PROJ_ROOT, "outputs", "150_storms_evaluation.csv")

df = pd.read_csv(csv_path)
print(f"Loaded {len(df)} storm results.")

# Filter rows where RBC overflow exists
df = df[df["rbc_cso"] > 0.0].dropna(subset=["rbc_cso"])
x_rbc_m = df["rbc_cso"] / 1e6

# Panel configurations with just letters and abbreviations (extended to DT-9)
panel_specs = [
    ("a)", "random_cso",    "v", "Random Action"),
    ("b)", "bc_cso",        "D", "BC-FTT"),
    ("c)", "ppo_cso",       "s", "PPO"),
    ("d)", "dt_depth1_cso", "o", "DT-1"),
    ("e)", "dt_depth2_cso", "o", "DT-2"),
    ("f)", "dt_depth3_cso", "o", "DT-3"),
    ("g)", "dt_depth4_cso", "o", "DT-4"),
    ("h)", "dt_depth5_cso", "o", "DT-5"),
    ("i)", "dt_depth6_cso", "o", "DT-6"),
    ("j)", "dt_depth7_cso", "o", "DT-7"),
    ("k)", "dt_depth8_cso", "o", "DT-8"),
    ("l)", "dt_depth9_cso", "o", "DT-9"),
]

if "peak_1hr_rain" not in df.columns:
    df_rain = pd.read_csv(os.path.join(_PROJ_ROOT, "data", "unified_precipitation.csv"))
    peaks = {}
    for col in df_rain.columns:
        if col != "Unnamed: 0":
            vals = df_rain[col].dropna().values
            max_1h = max([np.sum(vals[i:i+4]) for i in range(len(vals)-3)]) if len(vals) >= 4 else 0.5
            peaks[col] = max_1h
    storm_col = "storm" if "storm" in df.columns else "storm_name"
    df["peak_1hr_rain"] = df[storm_col].map(peaks).fillna(0.5)

vmin = df["peak_1hr_rain"].min()
vmax = df["peak_1hr_rain"].max()

cmap = plt.cm.bwr  
norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

# ------------------------------------------------------------------
# Figure Layout (4x3 Grid)
# ------------------------------------------------------------------
fig, axes = plt.subplots(4, 3, figsize=(15, 18), sharex=True, sharey=True)
axes = axes.flatten()

summary_data = []

# Dynamic Column Name Resolver
def get_col(requested_col, dataframe):
    if requested_col in dataframe.columns:
        return requested_col
    alt_map = {
        "bc_cso": "bc_ftt_cso",
        "ppo_cso": "ppo_mlp_cso"
    }
    for d in range(1, 10):
        alt_map[f"dt_depth{d}_cso"] = f"dt_depth_{d}_cso"
    alt = alt_map.get(requested_col, requested_col)
    if alt in dataframe.columns:
        return alt
    return requested_col

# ------------------------------------------------------------------
# Plot Panels
# ------------------------------------------------------------------
for idx, (label_letter, raw_col, marker, label) in enumerate(panel_specs):
    ax = axes[idx]
    col = get_col(raw_col, df)
    if col not in df.columns:
        continue
    ratio = df[col] / df["rbc_cso"]

    mask = (
        np.isfinite(x_rbc_m)
        & np.isfinite(ratio)
        & (x_rbc_m > 0)
    )

    ax.scatter(
        x_rbc_m[mask],
        ratio[mask],
        c=df.loc[mask, "peak_1hr_rain"],
        cmap=cmap,
        norm=norm,
        s=55,
        marker=marker,
        alpha=0.88,
        linewidths=0.5,
        edgecolors="#2C3E50",  
        zorder=3
    )

    # RBC reference line
    ax.axhline(
        1.0,
        color="#333333",
        linestyle="--",
        linewidth=1.8,
        alpha=0.9,
        zorder=2
    )

    # RBC Baseline text annotation written inside Panel A exclusively
    if idx == 0:
        ax.text(
            0.5, 0.85,
            "RBC Baseline (ratio = 1.0)",
            transform=ax.get_yaxis_transform(),
            fontsize=11,
            fontweight="bold",
            color="#333333",
            ha="left",
            va="bottom"
        )

    # Regional text labels
    ax.text(
        0.97, 0.97,
        "RBC better",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=11,
        color="#C0392B",
        style="italic"
    )

    ax.text(
        0.97, 0.03,
        "Strategy better",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=11,
        color="#2980B9",
        style="italic"
    )

    # Subplot identifier inside the plot area
    ax.text(
        0.04, 0.93,
        label_letter,
        transform=ax.transAxes,
        fontsize=15,
        va="top",
        ha="left"
    )

    ax.set_xlim(0, 21)
    ax.set_ylim(0, 2.6)
    ax.tick_params(labelsize=12)
    ax.grid(True, alpha=0.18, linewidth=0.5)

    # SOLID FRAME BORDERS 
    for spine in ["top", "right", "bottom", "left"]:
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_color("#2C3E50")
        ax.spines[spine].set_linewidth(1.2)

    pct = (ratio[mask] < 1.0).mean() * 100
    med = np.nanmedian(ratio[mask])
    summary_data.append((label, ratio[mask].mean(), med, pct))

# ------------------------------------------------------------------
# Global Axis Labels
# ------------------------------------------------------------------
fig.supxlabel("RBC Total Overflows (Million ft³)", fontsize=16, y=0.04)
fig.supylabel("Overflow Ratio (Strategy / RBC)", fontsize=16, x=0.04)

# Tight layout configuration
fig.tight_layout(rect=[0.05, 0.06, 0.88, 0.95])

# ------------------------------------------------------------------
# Shared Colorbar
# ------------------------------------------------------------------
cax = fig.add_axes([0.91, 0.15, 0.02, 0.7])
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cb = fig.colorbar(sm, cax=cax)
cb.set_label("Peak 1-Hour Precipitation (in)", fontsize=15, labelpad=14)
cb.ax.tick_params(labelsize=12)

# ------------------------------------------------------------------
# Title
# ------------------------------------------------------------------
fig.suptitle(
    "Relative CSO Reduction vs. Rule-Based Control (RBC)",
    fontsize=16,
    y=0.98
)

# ------------------------------------------------------------------
# Save + Display
# ------------------------------------------------------------------
plt.savefig("D:\\PhD research\\Optimal Transport\\cso_control_pipeline\\plots\\plot1_3x3_grid\\relative_cso_reduction_comparison.png", dpi=300, bbox_inches="tight")
plt.savefig("D:\\PhD research\\Optimal Transport\\cso_control_pipeline\\plots\\plot1_3x3_grid\\relative_cso_reduction_comparison.pdf", bbox_inches="tight")
plt.show()

# ------------------------------------------------------------------
# Summary Table
# ------------------------------------------------------------------
summary_df = pd.DataFrame(
    summary_data,
    columns=["Method", "Mean Ratio", "Median Ratio", "% Better than RBC"]
)
print("\nSummary Statistics")
print(summary_df.round(3).to_string(index=False))