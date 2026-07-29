import os
script_dir = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.abspath(os.path.join(script_dir, ..", "...", "...))
# %%matplotlib inline

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

# ------------------------------------------------------------------
# Directory configuration
# ------------------------------------------------------------------
target_dir = r"_PROJ_ROOT\plots\plot5_post_noise_evaluation"
csv_path = os.path.join(target_dir, "summary_table.csv")

if not os.path.exists(csv_path):
    print(f"Error: 'summary_table.csv' not found at {csv_path}.")
else:

    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} evaluation records.")

    # ------------------------------------------------------------------
    # Global style
    # ------------------------------------------------------------------
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman"] + plt.rcParams["font.serif"]

    # ------------------------------------------------------------------
    # Depth handling (D1–D9)
    # ------------------------------------------------------------------
    DEPTH_ORDER = [f"D{d}" for d in range(1, 10)]
    df = df[df["depth"].isin(DEPTH_ORDER)].copy()

    # ------------------------------------------------------------------
    # Panel labels
    # ------------------------------------------------------------------
    PANEL_SPECS = {
        5:  r"a) $\sigma$ = 5%",
        10: r"b) $\sigma$ = 10%",
        20: r"c) $\sigma$ = 20%",
        30: r"d) $\sigma$ = 30%",
    }

    # ------------------------------------------------------------------
    # Colors (Updated from Green to Blue)
    # ------------------------------------------------------------------
    STD_COLOR = "#C0392B"
    BLUE_COLOR = "#2980B9"

    # ------------------------------------------------------------------
    # Figure (tighter + larger fonts)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(
        2, 2,
        figsize=(14.5, 10.5),
        sharex=True,
        sharey=True
    )

    axes = axes.flatten()

    # ------------------------------------------------------------------
    # Plot panels
    # ------------------------------------------------------------------
    for ax, nf_int in zip(axes, [5, 10, 20, 30]):

        sub = df[df["noise_pct"] == nf_int].copy()

        if sub.empty:
            ax.set_title(f"No data for σ = {nf_int}%", fontsize=14)
            continue

        sns.violinplot(
            data=sub,
            x="depth",
            y="ratio",
            hue="variant",
            order=DEPTH_ORDER,
            hue_order=["Standard DT", "Resilient DT"],
            split=True,
            inner="quart",
            linewidth=0.9,
            palette={
                "Standard DT": STD_COLOR,
                "Resilient DT": BLUE_COLOR
            },
            cut=0.5,
            density_norm="width",
            ax=ax
        )

        if ax.get_legend() is not None:
            ax.get_legend().remove()

        # --------------------------------------------------------------
        # Limits
        # --------------------------------------------------------------
        y_lo, y_hi = 0.85, 1.10
        ax.set_ylim(y_lo, y_hi)

        # --------------------------------------------------------------
        # RBC line (Reference updated to Solid Black for crisp execution)
        # --------------------------------------------------------------
        ax.axhline(
            1.0,
            color="#000000",
            ls="--",
            lw=1.8,
            alpha=0.95
        )

        # Background ax.axhspan bands removed entirely here to keep background clear white

        # --------------------------------------------------------------
        # Region labels
        # --------------------------------------------------------------
        ax.text(
            0.97, 0.97,
            "RBC better",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=12,
            color="#C0392B",
            style="italic"
        )

        ax.text(
            0.97, 0.03,
            "Strategy better",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=12,
            color="#2980B9",
            style="italic"
        )

        # --------------------------------------------------------------
        # Panel label (bigger)
        # --------------------------------------------------------------
        ax.text(
            0.04, 0.93,
            PANEL_SPECS[nf_int],
            transform=ax.transAxes,
            fontsize=16,
            va="top",
            ha="left"
        )

        # --------------------------------------------------------------
        # Styling (Borders + Grid Polish)
        # --------------------------------------------------------------
        ax.tick_params(labelsize=13)
        ax.grid(True, axis="y", linestyle=":", alpha=0.2, linewidth=0.6)

        # ── SOLID FRAME BORDERS ───────────────────────────────────────
        for spine in ["top", "right", "bottom", "left"]:
            ax.spines[spine].set_visible(True)
            ax.spines[spine].set_color("#2C3E50")
            ax.spines[spine].set_linewidth(1.2)

        ax.set_xlabel("")
        ax.set_ylabel("")

    # ------------------------------------------------------------------
    # Global labels (bigger)
    # ------------------------------------------------------------------
    fig.supxlabel("Decision Tree Depth", fontsize=18, y=0.04)
    fig.supylabel("Overflow / RBC Ratio", fontsize=18, x=0.04)

    # ------------------------------------------------------------------
    # Legend INSIDE plot (bottom-right area)
    # ------------------------------------------------------------------
    handles = [
        mpatches.Patch(
            facecolor=STD_COLOR,
            edgecolor="#2C3E50",
            alpha=0.85,
            label="Standard DT"
        ),
        mpatches.Patch(
            facecolor=BLUE_COLOR,
            edgecolor="#2C3E50",
            alpha=0.85,
            label="Uncertainty trained DT"
        ),
        plt.Line2D(
            [0], [0],
            color="#000000",
            ls="--",
            lw=1.8,
            label="RBC (ratio = 1.0)"
        ),
    ]

    # INSIDE placement (bottom-right subplot region)
    fig.legend(
        handles=handles,
        loc="lower right",
        bbox_to_anchor=(0.97, 0.78),
        fontsize=16,
        frameon=True,
        framealpha=0.9
    )

    # ------------------------------------------------------------------
    # Tighter layout
    # ------------------------------------------------------------------
    fig.tight_layout(rect=[0.03, 0.05, 0.98, 0.95])

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    png_save_path = os.path.join(target_dir, "gate_robust_violin.png")
    pdf_save_path = os.path.join(target_dir, "gate_robust_violin.pdf")

    plt.savefig(png_save_path, dpi=300, bbox_inches="tight")
    plt.savefig(pdf_save_path, bbox_inches="tight")

    print(f"Saved:\n{png_save_path}\n{pdf_save_path}")

    plt.show()