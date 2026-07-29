import os
import shutil
import pandas as pd
import matplotlib.pyplot as plt

script_dir = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.abspath(os.path.join(script_dir, "..", ".."))

art_dir = r"C:\Users\Zain Syed\.gemini\antigravity\brain\d29e0c50-2ae5-4327-b096-5338cb526200"

# ============================================================================
# PATHS
# ============================================================================
CSV_PATH = os.path.join(_PROJ_ROOT, "data", "dt_sensitivity_all_30storms_correlations.csv")
if not os.path.exists(CSV_PATH):
    CSV_PATH = os.path.join(script_dir, "dt_sensitivity_all_30storms_correlations.csv")

OUT_DIR  = script_dir
PLOT_DIR = script_dir

os.makedirs(PLOT_DIR, exist_ok=True)
if os.path.exists(art_dir):
    os.makedirs(art_dir, exist_ok=True)

# Load CSV
df = pd.read_csv(CSV_PATH)
df.columns = [c.strip() for c in df.columns]

# ============================================================================
# PLOT STYLING
# ============================================================================
# Enforce Times New Roman, standard weight (no bold), and clean academic styling.
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.weight": "normal",
    "axes.labelweight": "normal",
    "axes.titleweight": "normal",
    "font.size": 11,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 300,
})

# Create 1x2 panel figure sharing the Y-axis
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

# Define distinct colors and markers for each noise level
colors = {0.05: "#3182ce", 0.10: "#319795", 0.20: "#dd6b20", 0.30: "#e53e3e"}
markers = {0.05: "o", 0.10: "s", 0.20: "^", 0.30: "d"}

# ============================================================================
# PLOTTING LOOP
# ============================================================================
for ax, model_name, label_prefix in [(ax1, "Standard", "(a) Standard DTs"), (ax2, "Resilient", "(b) Uncertainty Trained DTs")]:
    
    # Setup grid and zero-reference line
    ax.grid(True, linestyle=":", alpha=0.5, zorder=1)
    ax.axhline(0, color="black", linestyle="--", linewidth=1.0, alpha=0.7, zorder=2)
    
    # Filter data for this specific model type
    sub_model = df[df["Model"] == model_name]
    
    # Plot a line for each sensor noise level
    for sigma in [0.05, 0.10, 0.20, 0.30]:
        sub_sigma = sub_model[sub_model["Sigma"] == sigma].sort_values("Depth")
        
        ax.plot(
            sub_sigma["Depth"], 
            sub_sigma["Corr_Gate_CSO"], 
            marker=markers[sigma], 
            color=colors[sigma], 
            linewidth=1.5, 
            label=f"Noise = {sigma:.0%}",
            zorder=3
        )
        
    # Axis labels and ticks
    ax.set_xlabel("Decision Tree Depth", fontweight="normal")
    ax.set_xticks(range(1, 10))
    ax.set_ylim(-1.05, 1.05)
    
    # Subplot text label (inside plot, non-bold, academic style)
    ax.text(0.02, 0.95, label_prefix, transform=ax.transAxes, fontsize=11, 
            fontweight="normal", va="top", ha="left", 
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=2))

# Set Y-axis label only on the left panel (since they share Y)
ax1.set_ylabel("Pearson Correlation Coefficient (r)", fontweight="normal")
ax1.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#E2E8F0")

# Adjust spacing to prevent overlap
plt.tight_layout()

# ============================================================================
# SAVE
# ============================================================================
# Save high-res PNG and vector PDF
png_path = os.path.join(OUT_DIR, "dt_chattering_cso_correlation.png")
pdf_path = os.path.join(OUT_DIR, "dt_chattering_cso_correlation.pdf")
plt.savefig(png_path, dpi=300, bbox_inches="tight")
plt.savefig(pdf_path, bbox_inches="tight")
plt.close()


print("Correlation plot generated successfully!")