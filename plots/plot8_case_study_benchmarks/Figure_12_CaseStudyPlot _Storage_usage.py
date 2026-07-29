import os
script_dir = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.abspath(os.path.join(script_dir, ..", "...", "...))
# -*- coding: utf-8 -*-
"""
Generate a premium 3-panel stacked bar chart illustrating utilized vs unutilized capacity
during active overflows for all 14 simulated controllers.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ------------------------------------------------------------------
# Global style configuration
# ------------------------------------------------------------------
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman"] + plt.rcParams.get("font.serif", [])
plt.rcParams["mathtext.fontset"] = "dejavuserif"

# Data path parsing safely managed via absolute reference variables
csv_path = r"_PROJ_ROOT\plots\plot8_case_study_benchmarks\case_study_unutilized_capacity_summary.csv"
if not os.path.exists(csv_path):
    raise FileNotFoundError(f"Expected summary CSV file not found at: {csv_path}")

df = pd.read_csv(csv_path)

# Map names for plotting consistency
name_mapping = {
    "RBC": "RBC (Native)", "BC-FTT": "BC-FTT", "PPO": "PPO", "GA": "GA", "DE": "DE",
    "DT-1": "DT-1", "DT-2": "DT-2", "DT-3": "DT-3", "DT-4": "DT-4", "DT-5": "DT-5",
    "DT-6": "DT-6", "DT-7": "DT-7", "DT-8": "DT-8", "DT-9": "DT-9"
}

# Clean data input to prevent NaN mapping failures
df["strategy"] = df["strategy"].astype(str).str.strip()
df["plot_name"] = df["strategy"].map(name_mapping).fillna(df["strategy"])

# Extract values safely
strategies = df["plot_name"].astype(str).tolist()
empty_pipe = df["avg_empty_pipe_pct"].tolist()
empty_basin = df["avg_empty_basin_pct"].tolist()
empty_system = df["avg_empty_system_pct"].tolist()

util_pipe = [100.0 - val for val in empty_pipe]
util_basin = [100.0 - val for val in empty_basin]
util_system = [100.0 - val for val in empty_system]

# ── Aesthetic Color Definition Upgrades ────────────────────────────────────
COLOR_UTIL = "#2980B9"      # Deep Blue: Active/Utilized storage
COLOR_UNUTIL = "#ECEFF1"    # Soft Light Gray: Passive/Unutilized capacity (Cleaner than hatching)
EDGE_COLOR = "#2C3E50"      # Dark slate for boundaries

# Setup figure canvas matrix
fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

# Intuitive, descriptive panel titles
panel_titles = [
    "a) Conduit Network Capacity",
    "b) Storage Basin Capacity",
    "c) Total System Capacity"
]

y_labels = [
    "Pipe Capacity Utilized (%)",
    "Basin Capacity Utilized (%)",
    "System Capacity Utilized (%)"
]

data_matrix = [
    (util_pipe, empty_pipe),
    (util_basin, empty_basin),
    (util_system, empty_system)
]

# ── Render Subplot Panels ──────────────────────────────────────────────────
for idx, ax in enumerate(axes):
    u_data, un_data = data_matrix[idx]
    
    # Grid mapping
    ax.grid(True, axis="y", linestyle=":", alpha=0.3, linewidth=0.6, zorder=0)
    
    # Stacked bars rendering sequence (Soft gray for unutilized, Blue for utilized)
    ax.bar(strategies, u_data, width=0.6, color=COLOR_UTIL, alpha=0.9, 
           edgecolor=EDGE_COLOR, linewidth=0.8, zorder=3)
    ax.bar(strategies, un_data, width=0.6, bottom=u_data, color=COLOR_UNUTIL, 
           alpha=0.85, edgecolor=EDGE_COLOR, linewidth=0.8, zorder=3)
    
    # Specific injection for Basin Storage Capacity Threshold (Panel B)
    if idx == 1:
        # Weir limit baseline threshold
        ax.axhline(37.0, color="#C0392B", linestyle="--", linewidth=2.0, zorder=5)
        # Structural boundary context label text
        ax.text(
            len(strategies) - 0.4, 37.5, 
            "Weir Spill Crest Threshold (37%)", 
            color="#C0392B", 
            fontsize=10.5, 
            fontweight="bold", 
            style="italic", 
            ha="right",
            va="bottom"
        )
    
    # Typography Sizing Upgrades
    ax.set_ylabel(y_labels[idx], fontsize=14, labelpad=8)
    ax.text(0.01, 0.93, panel_titles[idx], transform=ax.transAxes, fontsize=15, 
            fontweight="bold", va="top", ha="left", zorder=6)
    
    ax.set_ylim(0, 108)
    ax.tick_params(axis='y', labelsize=11)
    
    # ── SOLID FRAME BORDERS ───────────────────────────────────────
    for spine in ["top", "right", "bottom", "left"]:
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_color(EDGE_COLOR)
        ax.spines[spine].set_linewidth(1.2)

    # Add precision label descriptors ONLY for utilized portion to reduce clutter
    for i, u in enumerate(u_data):
        if u > 5.0:  # Only label if the bar is tall enough to fit text
            ax.text(i, u / 2.0, f"{u:.1f}%", ha="center", va="center", 
                    color="#FFFFFF", fontsize=9.5, fontweight="bold", zorder=4)

# Apply unified horizontal categorical axis configurations across base panel row
axes[-1].set_xticklabels(strategies, rotation=25, ha="right")
axes[-1].tick_params(axis='x', labelsize=12)
axes[-1].set_xlabel("Control Strategy", fontsize=16, labelpad=10)

# ── Global Legend Integration ──────────────────────────────────────────────
handles = [
    mpatches.Patch(facecolor=COLOR_UTIL, edgecolor=EDGE_COLOR, label="Utilized Capacity"),
    mpatches.Patch(facecolor=COLOR_UNUTIL, edgecolor=EDGE_COLOR, label="Unutilized (Available) Capacity"),
    plt.Line2D([0], [0], color="#C0392B", linestyle="--", linewidth=2.0, label="Weir Spill Crest Threshold (37%)")
]

fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=12, 
           frameon=True, framealpha=0.95, edgecolor="#BDC3C7", 
           bbox_to_anchor=(0.5, -0.02))

plt.tight_layout(rect=[0, 0.04, 1, 0.98])

# Target the data source folder explicitly for saving visual output assets
target_save_dir = os.path.dirname(csv_path)
plot_png_path = os.path.join(target_save_dir, "case_study_unutilized_capacity_all.png")
plot_pdf_path = os.path.join(target_save_dir, "case_study_unutilized_capacity_all.pdf")

fig.savefig(plot_png_path, dpi=300, bbox_inches="tight")
fig.savefig(plot_pdf_path, bbox_inches="tight")
print(f"Saved optimized unutilized capacity plot directly to data directory:\n  {plot_png_path}")

plt.show()