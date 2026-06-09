# Pursuit-Zeroshot

Code accompanying **Kim & Lee et al., 2026** — a study of zero-shot generalization in a naturalistic pursuit task, combining a graph-convolutional reinforcement-learning agent with neural recordings from the dorsal anterior cingulate cortex (dACC).

> **Preprint:** [bioRxiv 2026.03.30.715455](https://www.biorxiv.org/content/10.1101/2026.03.30.715455v1) · DOI: [10.1101/2026.03.30.715455](https://doi.org/10.1101/2026.03.30.715455)

The repository is split into two self-contained parts:

1. **`GCN_RL/`** — Reinforcement-learning agent model (JAX / PPO)
2. **`Matlab_Analysis/`** — Neural analysis of dACC recordings (MATLAB)
3. **`Figures/`** — Final paper figures (Main + Extended)

---

## Repository Structure

```text
Pursuit-Zeroshot/
├── GCN_RL/              # Part 1 — RL agent (Python / JAX)
│   ├── configs/         # YAML configs for train / test / preprocess / analysis
│   ├── data/            # Raw behavioral data (read-only)
│   ├── outputs/         # Checkpoints & intermediate pipeline artifacts
│   ├── results/         # Panel data, figures, statistics
│   ├── scripts/         # Train / test / evaluation / analysis entry points
│   ├── src/             # JAX-gym environment & GCN-RL architecture
│   └── requirements.txt
├── Matlab_Analysis/     # Part 2 — dACC neural analysis (MATLAB)
│   ├── RUN_ME.m         # Top-level analysis script
│   ├── Functions/       # Helper functions (GLM, TME, alignment, splines, …)
│   └── Sample_data/     # Example session and aggregated condition averages
└── Figures/             # Final figure outputs
    ├── Main/
    └── Extended/
```

---

## Part 1 — Reinforcement Learning Agent (`GCN_RL/`)

A custom JAX/Gym foraging environment and a PPO-trained GCN-RL agent. Full documentation, including the multi-level reproducibility pipeline (figures-only → evaluation → train-from-scratch), is in [`GCN_RL/README.md`](GCN_RL/README.md).

**Quick start**

```bash
conda create -n pursuit-rl python=3.11
conda activate pursuit-rl
pip install -r GCN_RL/requirements.txt
# Install JAX with GPU support — see https://jax.readthedocs.io/en/latest/installation.html
```

Reproduce the paper figures from cached panel data:

```bash
cd GCN_RL
python -m scripts.analysis.run_all_figures --config configs/analysis/figures.yaml
```

---

## Part 2 — Neural Analysis (`Matlab_Analysis/`)

MATLAB pipeline for analyzing dACC population activity during pursuit. Covers preprocessing, dimensionality analysis (scree, participation ratio, alignment index, Procrustes, trajectories), GLM fitting, and TME-based controls.

**Quick start**

1. Open MATLAB (tested on R2022b or later) and `cd` to `Matlab_Analysis/`.
2. Run [`RUN_ME.m`](Matlab_Analysis/RUN_ME.m). The script auto-adds `Functions/` to the path and processes the example session in `Sample_data/`.

---

## Requirements

**Python (RL agent)** — Python 3.11+, JAX 0.4.28, Flax 0.8.4, Optax 0.2.8, Distrax, NumPy, SciPy, pandas, statsmodels, matplotlib, seaborn. See [`GCN_RL/requirements.txt`](GCN_RL/requirements.txt). GPU strongly recommended for training.

**MATLAB (Neural analysis)** — MATLAB R2022b or later. Statistics and Machine Learning Toolbox required for GLM utilities.

---

## Citation

If you use this code, please cite:

> Kim, D., Lee, J., et al. (2026). *The Computational and Neural Basis of Zero-Shot Control in Dynamic Pursuit*. bioRxiv 2026.03.30.715455. https://doi.org/10.1101/2026.03.30.715455

```bibtex
@article{kim_lee_2026_pursuit_zeroshot,
  title     = {The Computational and Neural Basis of Zero-Shot Control in Dynamic Pursuit},
  author    = {Kim, Daehoon and Lee, James and others},
  journal   = {bioRxiv},
  year      = {2026},
  doi       = {10.1101/2026.03.30.715455},
  publisher = {Cold Spring Harbor Laboratory},
  url       = {https://www.biorxiv.org/content/10.1101/2026.03.30.715455v1}
}
```

---

## Contact

- **General questions & data availability** — please contact the corresponding author: [sbyoo@g.skku.edu](mailto:sbyoo@g.skku.edu)
- **Code questions** — please open an issue on this repository, or email the relevant author directly:
  - **GCN-RL (`GCN_RL/`)** — [kim.daehoon03@gmail.com](mailto:kim.daehoon03@gmail.com)
  - **MATLAB analysis (`Matlab_Analysis/`)** — [korea.jameslee@gmail.com](mailto:korea.jameslee@gmail.com)
