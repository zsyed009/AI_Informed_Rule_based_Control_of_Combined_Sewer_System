import os
script_dir = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.abspath(os.path.join(script_dir, ..", "...", "...))
# -*- coding: utf-8 -*-
"""
Case Study Benchmarks Plotting and Analysis Notebook Code
=========================================================
This script reads the generated CSV datasets for the event:
'case_study_August_28_2020' and reproduces paper-ready plots.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ------------------------------------------------------------------
# Global style configuration
# ------------------------------------------------------------------
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman"] + plt.rcParams.get("font.serif", [])
plt.rcParams["mathtext.fontset"] = "dejavuserif"

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR = r"_PROJ_ROOT\plots\plot8_case_study_benchmarks"

UNCERTAINTY_CSV = os.path.join(BASE_DIR, "case_study_uncertainty_data.xlsx")
TIMESERIES_CSV  = os.path.join(BASE_DIR, "case_study_timeseries_data.csv")

# ── Load data ──────────────────────────────────────────────────────────────
print(f"Target Project Directory: {BASE_DIR}\n")
print("Loading datasets...")
try:
    df_mc   = pd.read_excel(UNCERTAINTY_CSV)
    df_ts   = pd.read_csv(TIMESERIES_CSV)

except FileNotFoundError as e:
    print(f"\n[CRITICAL ERROR]: {e}")
    raise

print(f"  Loaded {len(df_mc)} MC uncertainty rows.")
print(f"  Loaded {len(df_ts)} time-series timesteps.")

# ── Color & Layout Definitions ─────────────────────────────────────────────
CTRL_COLORS = {
    "RBC":      "#757575",
    "BC-FTT":   "#FFEBEE",
    "PPO":      "#FFCDD2",
    "GA":       "#EF9A9A",
    "DE":       "#E57373",
    "DT-1":     "#E3F2FD",
    "DT-2":     "#BBDEFB",
    "DT-3":     "#90CAF9",
    "DT-4":     "#64B5F6",
    "DT-5":     "#42A5F5",
    "DT-6":     "#2196F3",
    "DT-7":     "#1E88E5",
    "DT-8":     "#1565C0",
    "DT-9":     "#0D47A1"
}

NOISE_COLORS = ["#FADBD8", "#F1948A", "#E74C3C", "#943126"]

# ── 2. Plotting Functions ──────────────────────────────────────────────────
def plot_4panel_comparative_violin():
    print("\nGenerating Figure 1: 4-Panel Comparative Violin Plot...")
    noise_levels = [5, 10, 20, 30]
    method_order = ["BC-FTT", "PPO", "GA", "DE"] + [f"DT-{d}" for d in range(1, 10)]
    positions = list(range(1, len(method_order) + 1))
    rbc_total = 10.28906 # RBC overflows

    det_points = {}
    for m in method_order:
        m_df = df_ts[df_ts["strategy"] == m] if "strategy" in df_ts.columns else pd.DataFrame()
        if len(m_df) > 0:
            det_points[m] = m_df["cum_overflow_mcf"].iloc[-1]
        else:
            fallback = df_mc[(df_mc["method"] == m) & (df_mc["noise_pct"] == 5)]["overflow_mcf"]
            det_points[m] = fallback.mean() if len(fallback) > 0 else 0.0

    fig, axes = plt.subplots(2, 2, figsize=(15, 11), sharex=True, sharey=True)
    axes = axes.flatten()

    panel_specs = {
        5:  r"a) $\sigma$ = 5% Noise",
        10: r"b) $\sigma$ = 10% Noise",
        20: r"c) $\sigma$ = 20% Noise",
        30: r"d) $\sigma$ = 30% Noise",
    }

    for ax, noise_pct in zip(axes, noise_levels):
        data = []
        for m in method_order:
            sub = df_mc[(df_mc["method"] == m) & (df_mc["noise_pct"] == noise_pct)]
            data.append(sub["overflow_mcf"].values if len(sub) > 0 else np.zeros(20))

        parts = ax.violinplot(data, positions=positions, widths=0.65,
                              showmedians=True, showextrema=True, bw_method=0.4)

        for i, (pc, m) in enumerate(zip(parts["bodies"], method_order)):
            pc.set_facecolor(CTRL_COLORS.get(m, "#757575"))
            pc.set_alpha(0.85)
            pc.set_edgecolor("#2C3E50")
            pc.set_linewidth(1.0)

        parts["cmedians"].set_color("#2C3E50")
        parts["cmedians"].set_linewidth(2.0)
        for key in ["cbars", "cmaxes", "cmins"]:
            parts[key].set_color("#7F8C8D")
            parts[key].set_linewidth(1.0)

        rng = np.random.default_rng(99)
        for i, vals in enumerate(data):
            if len(vals) > 0 and not np.all(vals == 0):
                jit = rng.uniform(-0.16, 0.16, len(vals))
                ax.scatter(positions[i] + jit, vals,
                           color=CTRL_COLORS.get(method_order[i], "#757575"), s=12, alpha=0.40,
                           edgecolors="white", lw=0.3, zorder=4)

        ax.axhline(rbc_total, color="#C0392B", ls="--", lw=1.8, alpha=0.95, zorder=2)

        for i, m in enumerate(method_order):
            ax.scatter(positions[i], det_points[m],
                       marker="D", s=35, color=CTRL_COLORS.get(m, "#757575"),
                       edgecolors="black", lw=0.8, zorder=5)

        ax.text(0.04, 0.94, panel_specs[noise_pct], transform=ax.transAxes,
                fontsize=16, va="top", ha="left")

        ax.set_xticks(positions)
        ax.set_xticklabels(method_order, rotation=35, ha="right")
        ax.tick_params(labelsize=14)
        ax.grid(True, axis="y", linestyle=":", alpha=0.2, linewidth=0.6)

        for spine in ["top", "right", "bottom", "left"]:
            ax.spines[spine].set_visible(True)
            ax.spines[spine].set_color("#2C3E50")
            ax.spines[spine].set_linewidth(1.2)

    fig.supxlabel("Control Strategy", fontsize=18, y=0.03)
    fig.supylabel("Total Overflow + Flooding (Million ft³)", fontsize=18, x=0.03)

    legend_patches = [mpatches.Patch(facecolor=CTRL_COLORS[m], edgecolor="#2C3E50", label=m, alpha=0.85)
                      for m in ["BC-FTT", "PPO", "GA", "DE", "DT-1", "DT-5", "DT-9"]]
    legend_patches.append(plt.Line2D([0], [0], color="#C0392B", ls="--", lw=1.8, label="RBC Baseline"))
    legend_patches.append(plt.scatter([], [], marker="D", color="gray", edgecolors="black", lw=0.8, s=35, label="Det. Baseline (0% Noise)"))

    fig.legend(handles=legend_patches, loc="lower center", ncol=9,
               fontsize=13, frameon=True, framealpha=0.90, bbox_to_anchor=(0.5, -0.04))

    fig.tight_layout(rect=[0.02, 0.05, 0.98, 0.98])
    fig.savefig(os.path.join(BASE_DIR, "violin_all_controllers_comparative.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(BASE_DIR, "violin_all_controllers_comparative.pdf"), bbox_inches="tight")
    plt.show()

def plot_violins_by_controller():
    noise_levels  = [5, 10, 20, 30]
    noise_labels  = ["5%", "10%", "20%", "30%"]
    positions     = [1, 2, 3, 4]
    target_ctrls  = ["BC-FTT", "PPO", "GA", "DE", "DT-1", "DT-4", "DT-6", "DT-8", "DT-9"]
    rbc_total     = 10.28906

    fig, axes = plt.subplots(3, 3, figsize=(16, 13), sharey=True)
    axes = axes.flatten()

    for ax, ctrl_name in zip(axes, target_ctrls):
        data_by_noise = [df_mc[(df_mc["method"] == ctrl_name) & (df_mc["noise_pct"] == nf)]["overflow_mcf"].values for nf in noise_levels]

        parts = ax.violinplot(data_by_noise, positions=positions, widths=0.6,
                              showmedians=True, showextrema=True, bw_method=0.35)

        for i, pc in enumerate(parts["bodies"]):
            pc.set_facecolor(NOISE_COLORS[i])
            pc.set_alpha(0.85)
            pc.set_edgecolor("#2C3E50")
            pc.set_linewidth(1.0)

        parts["cmedians"].set_color("#2C3E50")
        parts["cmedians"].set_linewidth(2.0)
        for key in ["cbars", "cmaxes", "cmins"]:
            parts[key].set_color("#7F8C8D")
            parts[key].set_linewidth(1.0)

        rng = np.random.default_rng(42)
        for i, vals in enumerate(data_by_noise):
            if len(vals) > 0:
                jit = rng.uniform(-0.14, 0.14, len(vals))
                ax.scatter(positions[i] + jit, vals,
                           color=NOISE_COLORS[i], s=12, alpha=0.45,
                           edgecolors="white", lw=0.3, zorder=3)

        det_df = df_ts[df_ts["strategy"] == ctrl_name] if "strategy" in df_ts.columns else pd.DataFrame()
        if len(det_df) > 0:
            det_val = det_df["cum_overflow_mcf"].iloc[-1]
            ax.axhline(det_val, color="#2980B9", ls="--", lw=1.5, alpha=0.9)

        ax.axhline(rbc_total, color="#757575", ls=":", lw=1.5, alpha=0.8)

        ax.text(0.05, 0.93, f"Model: {ctrl_name}", transform=ax.transAxes, fontsize=14, fontweight="bold", va="top")
        ax.set_xticks(positions)
        ax.set_xticklabels(noise_labels)
        ax.tick_params(labelsize=14)
        ax.grid(True, axis="y", linestyle=":", alpha=0.2, linewidth=0.6)

        for spine in ["top", "right", "bottom", "left"]:
            ax.spines[spine].set_visible(True)
            ax.spines[spine].set_color("#2C3E50")
            ax.spines[spine].set_linewidth(1.2)

    fig.supxlabel("Observation Feature Noise Levels", fontsize=18, y=0.03)
    fig.supylabel("Total Volumetric Overflow (Million ft³)", fontsize=18, x=0.03)

    patches = [mpatches.Patch(facecolor=c, alpha=0.85, edgecolor="#2C3E50", label=f"Gaussian Noise $\sigma$ = {l}")
               for c, l in zip(NOISE_COLORS, ["5%", "10%", "20%", "30%"])]
    patches.append(plt.Line2D([0], [0], color="#2980B9", ls="--", lw=1.5, label="Deterministic Baseline"))
    patches.append(plt.Line2D([0], [0], color="#757575", ls=":", lw=1.5, label="Rule-Based Control (RBC)"))

    fig.legend(handles=patches, loc="lower center", ncol=6, fontsize=13, bbox_to_anchor=(0.5, -0.02), frameon=True)

    fig.tight_layout(rect=[0.02, 0.04, 0.98, 0.98])
    fig.savefig(os.path.join(BASE_DIR, "violin_all_controllers_grouped.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(BASE_DIR, "violin_all_controllers_grouped.pdf"), bbox_inches="tight")
    plt.show()

def plot_cumulative_overflow_timeseries():
    print("Generating Figure 3: Cumulative Overflow Time-Series...")
    fig, ax = plt.subplots(figsize=(12, 6.5))
    strategies_to_plot = ["RBC", "BC-FTT", "PPO", "GA", "DE", "DT-1", "DT-4", "DT-6", "DT-8", "DT-9"]

    for strat in strategies_to_plot:
        strat_df = df_ts[df_ts["strategy"] == strat] if "strategy" in df_ts.columns else pd.DataFrame()
        if len(strat_df) == 0: continue

        is_baseline = strat in ["RBC", "DT-1"]
        ax.plot(strat_df["time_hours"], strat_df["cum_overflow_mcf"],
                color=CTRL_COLORS.get(strat, "#757575"), lw=2.5 if not is_baseline else 1.8,
                ls="--" if strat == "RBC" else "-", label=strat, zorder=5 if strat == "PPO" else 4)

    ax.set_xlabel("Simulation Horizon Timeline (Hours)", fontsize=14)
    ax.set_ylabel("Cumulative Volume Discharged (Million ft³)", fontsize=14)
    ax.tick_params(labelsize=12)
    ax.legend(fontsize=11, ncol=2, frameon=True, loc="upper left", framealpha=0.9)
    ax.set_xlim(left=0, right=df_ts["time_hours"].max() if len(df_ts) > 0 else 24)
    ax.set_ylim(bottom=-0.1)
    ax.grid(True, axis="y", linestyle=":", alpha=0.2, linewidth=0.6)

    for spine in ["top", "right", "bottom", "left"]:
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_color("#2C3E50")
        ax.spines[spine].set_linewidth(1.2)

    plt.tight_layout()
    fig.savefig(os.path.join(BASE_DIR, "cumulative_overflow_all_comprehensive.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(BASE_DIR, "cumulative_overflow_all_comprehensive.pdf"), bbox_inches="tight")
    plt.show()

def plot_storage_utilisation_timeseries():
    print("Generating Figure 4: Storage Tank Utilisation Time-Series...")
    tanks = {
        "tank_a_pct": "a) Storage Basin 35442 (Tank A)",
        "tank_b_pct": "b) Storage Basin 35440 (Tank B)",
        "tank_c_pct": "c) Storage Basin 35391 (Tank C)",
        "tank_d_pct": "d) Storage Basin 35390 (Tank D)"
    }
    strategies_to_plot = ["RBC", "BC-FTT", "PPO", "GA", "DE", "DT-6"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), sharex=True, sharey=True)
    axes = axes.flatten()
    max_time = df_ts["time_hours"].max() if len(df_ts) > 0 else 24

    for ax, (col, title) in zip(axes, tanks.items()):
        for strat in strategies_to_plot:
            strat_df = df_ts[df_ts["strategy"] == strat] if "strategy" in df_ts.columns else pd.DataFrame()
            if len(strat_df) == 0 or col not in strat_df.columns: continue

            ax.plot(strat_df["time_hours"], strat_df[col],
                    color=CTRL_COLORS.get(strat, "#757575"), lw=2.0,
                    ls="--" if strat == "RBC" else "-", label=strat, alpha=0.85)

        ax.text(0.04, 0.94, title, transform=ax.transAxes, fontsize=12, fontweight="bold", va="top")
        ax.set_ylim(0, 105)
        ax.set_xlim(0, max_time)
        ax.axhline(100, color="#C0392B", ls=":", lw=1.2, alpha=0.8)
        ax.grid(True, axis="y", linestyle=":", alpha=0.2, linewidth=0.6)
        ax.tick_params(labelsize=11)

        for spine in ["top", "right", "bottom", "left"]:
            ax.spines[spine].set_visible(True)
            ax.spines[spine].set_color("#2C3E50")
            ax.spines[spine].set_linewidth(1.2)

    fig.supxlabel("Simulation Time Vector (Hours)", fontsize=15, y=0.04)
    fig.supylabel("Volumetric Storage Utilization Metric (%)", fontsize=15, x=0.03)

    handles = [plt.Line2D([0], [0], color=CTRL_COLORS.get(n, "#757575"), lw=2, ls="--" if n == "RBC" else "-", label=n)
               for n in strategies_to_plot]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=11, frameon=True, bbox_to_anchor=(0.5, -0.01))

    fig.tight_layout(rect=[0.02, 0.05, 0.98, 0.98])
    fig.savefig(os.path.join(BASE_DIR, "storage_utilisation_comprehensive.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(BASE_DIR, "storage_utilisation_comprehensive.pdf"), bbox_inches="tight")
    plt.show()

# ── Run execution framework ────────────────────────────────────────────────
plot_4panel_comparative_violin()
plot_violins_by_controller()
plot_cumulative_overflow_timeseries()
plot_storage_utilisation_timeseries()

print(f"\n[SUCCESS]: All formatting adjustments executed. Assets saved directly to:\n  {BASE_DIR}")