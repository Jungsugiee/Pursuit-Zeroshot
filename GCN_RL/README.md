# Part 1: Reinforcement Learning Agent Model

*Code written by Daehoon.*

## Introduction

This sub-repository contains the Python source code for the custom JAX/Gym-based foraging environment and the PPO-trained reinforcement learning agents.

## Repository Structure

The project is organized to follow a clear data pipeline (`Data` -> `Outputs` -> `Results`).

```text
├── config/                 # YAML configuration files for experiments and pipelines (train, test, preprocess, analysis)
├── data/                   # (Read-only) Raw monkey behavioral data, static examples.
├── outputs/                # Model weights (checkpoints) and intermediate pipeline artifacts (raw test data, preprocessed data)
├── results/                # Final panel data for generating paper figures (plot_data), plot images (figures), and statistics (stats)
├── scripts/                # Execution scripts (train, test, evaluation pipeline, analysis)
└── src/                    # Core source code (JAX-gym environment, GCN-RL model architecture)
```

## Installation

This code was written in Python 3.11+ and uses JAX for GPU acceleration.

```bash
# 1. Create and activate a conda environment
conda create -n pursuit-rl python=3.11
conda activate pursuit-rl

# 2. Install required packages
pip install -r requirements.txt

# 3. Install JAX with GPU support (Crucial for performance)
# Please install the appropriate JAX version for your CUDA environment
# following the official documentation: https://jax.readthedocs.io/en/latest/installation.html
```

## Data & Model Checkpoints

Due to file size constraints, the raw monkey data and the trained model checkpoints are hosted externally. **To run the full pipeline, please download the data from the link below and place it in the specified directories.**

- **Dataset & Checkpoints Download Link:**
- Please extract the downloaded files and place them in the data/monkey_data/ and outputs/ directories, respectively."

---

## Reproducing the Paper

For the convenience of reviewers and researchers, we provide three levels of reproducibility.

### Level 1: Reproducing Figures (Fastest)

The fastest way to verify the figures in the paper. The pre-processed and aggregated lightweight panel data is already included in `results/panel_data/`.

```bash
python -m scripts.analysis.run_all_figures --config configs/analysis/figures.yaml
```

### Level 2: Evaluation & Analysis Pipeline

The full pipeline to run Generalization, Prediction, and Affordance tests using pre-trained model weights and raw monkey data, followed by data processing. _(Requires downloading the data above)._

```bash
# 1. Run tests using the pre-trained model to generate raw outputs
# Avaliable <model_name> options: gcn_rl, without_affd
python scripts/test.py --config config/test/test_<model_name>.yaml

# 2. Preprocessing pipeline (Affordance, Generalization, prediction)
python -m scripts.evaluation.pipeline.generalization.run --config configs/preprocess/generalization.yaml
python -m scripts.evaluation.pipeline.affordance.run --config configs/preprocess/affordance.yaml
python -m scripts.evaluation.pipeline.prediction.run --config configs/preprocess/prediction.yaml

# 3. Aggregate data for figure panels
python -m scripts.analysis.run_all_figures --config configs/analysis/figures.yaml
```

### Level 3: Training from Scratch

Train the GCN-RL model from scratch in the JAX-gym environment. (GPU recommended).

```bash
python scripts/runs/train.py --config config/train.yaml
```

> **Note:** Because JAX uses XLA compilation, exact bitwise-identical reproduction may vary across hardware, backend, CUDA, and software versions, even when using the same nominal seeds. The provided pipeline is intended to reproduce the reported aggregate seed-level results rather than guarantee identical individual trial sequences across all computing environments.

## Acknowledgments

Parts of the PPO training pipeline were adapted from PureJaxRL:
https://github.com/luchris429/purejaxrl

The implementation was modified for the task environment and model architectures used in this study.
