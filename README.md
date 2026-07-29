# Uncertainty-Aware Decision Trees for Resilient Urban Stormwater Control

This repository contains the complete, self-contained Python code, data generation scripts, dynamic SWMM hydraulic evaluation framework, trained model weights, and publication visualization code for **Uncertainty-Aware Decision Trees in Real-Time Combined Sewer Overflow (CSO) Control**.

---

## 📌 Repository Architecture

```
cso_control_pipeline/
├── data/                       # Datasets, precipitation profiles, & RBC baselines
│   ├── unified_precipitation.csv
│   ├── rbc_baselines.json
│   ├── task4_benchmark.csv
│   ├── expert_transitions.npz
│   └── 150_storms_evaluation_final.csv
├── env/                        # Gym-compatible SWMM environment wrapper
│   └── swmm_rl_env.py
├── model/                      # SWMM hydraulic network input model (.inp)
│   └── 7MPF_CSO_08.inp
├── models/                     # Trained model weights & rule pickles
│   ├── Std_DT/                 # Standard Decision Trees (Depths 1–9)
│   ├── kd_resilient_5/         # Noise-augmented Resilient DTs (5% Noise)
│   ├── kd_resilient_10/        # Noise-augmented Resilient DTs (10% Noise)
│   ├── kd_resilient_20/        # Noise-augmented Resilient DTs (20% Noise)
│   ├── kd_resilient_30/        # Noise-augmented Resilient DTs (30% Noise)
│   ├── ppo_per_storm/          # Proximal Policy Optimization (PPO) Deep RL
│   └── bc_ftt/                 # Behavior Cloning Transformer (BC-FTT)
├── pipeline/
│   ├── data_generation/        # Pre-processing & expert dataset generation
│   ├── training_scripts/       # PPO, BC-FTT, Standard DT, & Resilient DT training
│   └── swmm_evaluation_scripts/# 150-storm SWMM evaluation & sensitivity suite
├── plots/                      # Publication figure generators
│   ├── plot5_post_noise_evaluation/
│   └── plot10_sensor_sensitivity/
├── requirements.txt            # Python dependencies
└── README.md                   # Repository documentation
```

---

## 🚀 Quickstart & Installation

### 1. Prerequisites
Ensure Python 3.10+ is installed on your system.

```bash
git clone https://github.com/your-username/cso_control_pipeline.git
cd cso_control_pipeline
pip install -r requirements.txt
```

> **Note on Private Data & SWMM Model**:
> The raw SWMM input model (`model/*.inp`) and local rain gauge data (`data/unified_precipitation.csv`) are proprietary/sensitive assets and excluded via `.gitignore`. All pre-computed evaluation results (`150_storms_evaluation_final.csv`), benchmark files, trained decision trees, and figure generation scripts are fully included for instant reproduction.

---

## 📊 Reproducing Key Paper Figures

All figure scripts are self-contained and draw directly from internal relative paths.

### 1. Figure 8: Gate Jitter Suppression under Sensor Noise
Runs dynamic SWMM simulations under 20% sensor noise and renders the 5-gate trajectory time series with upside-down rain hyetograph overlays:

```bash
python plots/plot10_sensor_sensitivity/Figure8_gate_jitter.py
```

### 2. Figure 9: Pearson Correlation Analysis of Control Stability
Computes gate chattering correlation ($r$) against CSO volume change across depths 1 to 9:

```bash
python plots/plot10_sensor_sensitivity/Figure9_plot_correlation_analysis.py
```

### 3. Figure 7: 150-Storm Hydraulic Evaluation Grid
Generates split-violin plots evaluating performance ratios across all 150 storm events:

```bash
python plots/plot5_post_noise_evaluation/Figure7_150_storms_grid.py
```

---

## 🏋️ Model Training

To retrain models from scratch:

* **Train Standard Decision Trees (Depths 1–9)**:
  ```bash
  python models/training_scripts/decision_trees_standard/train_dt_hof.py
  ```

* **Train Uncertainty-Aware Resilient Decision Trees (36 Models across Noise Spectrum)**:
  ```bash
  python models/training_scripts/decision_trees_resilient/train_uncertainty_dt_spectrum.py
  ```

---

## 📜 Citation & License
This repository is released under the MIT License. If you use this codebase or dataset in your research, please cite our paper.