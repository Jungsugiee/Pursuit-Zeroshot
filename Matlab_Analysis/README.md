# Matlab Analysis

This folder contains the MATLAB analysis pipeline that reproduces the neural and
behavioral analyses reported in the paper. **The code is set up as a worked
example on a single representative session** (`Sample_data/Pacman_dacc_session1.mat`).
It is not the full multi-session pipeline used to produce the published figures —
it is a self-contained demo so a reader can step through every analysis on one
dataset, see the data shapes, and confirm the implementation matches the methods
text.

## Quick start

`RUN_ME.m` runs every section end-to-end on the sample session. You can also run them one at a time in the
editor.

## Layout

```
Matlab_Analysis/
├── RUN_ME.m            % main driver script — one cell per analysis
├── Functions/          % helper functions, one per file
├── Sample_data/        % single-session demo data (vars, psths, etc.)
└── README.md
```

## What `RUN_ME.m` does

| Section | Figure(s) | Contents |
|---|---|---|
| 1 | — | Load the session, run `f_process_sess` then `f_detect_com`, cache into `all_data` |
| 2 | Fig 1 | PCA scree plot + bootstrap CI for P1 vs P2 task |
| 3 | Fig 2 | Participation ratio with bootstrap CI |
| 4 | Fig 3 | Alignment index P2→P1 with TME null + split-half noise ceiling |
| 5 | Fig 4 | Procrustes disparity with TME null |
| 6 | Fig 5 | PCA trajectory plots for P1 and P2 |
| 7 | Fig 6 | Spline LNP GLM: per-neuron forward-search model selection, Fisher-combined p, BH-FDR, example tuning |
| 8 | Fig 7 | Cross-session decoder of prey distance and angle (chunked into pseudo-sessions for SEM) |
| 9 | Fig 8, 9 | Change-of-mind exit-aligned population analysis: CoM coding axis projection and cross-validated AUC |

All sections after Section 1 reuse the cached `all_data(1)` struct — no section
re-loads or re-processes the `.mat` file.

## Functions

All functions live in `Functions/` and are added to the path at the top of
`RUN_ME.m`. Each is a single `.m` file matching its function name.

### Data processing

- **`f_process_sess(vars)`** — Splits trials into 1-prey and 2-prey conditions,
  computes kinematic feature matrices per trial (8 columns for 1-prey,
  66 columns for 2-prey including positions, velocities, accelerations, cosine
  similarities at lags 1–5, distances, values, rewards, affordances, and
  affordance derivatives). Returns `feature_data`, `trial_labels`,
  `idx_1prey`, `idx_2prey`.

- **`f_detect_com(feature_data, trial_labels, idx_2prey)`** — Three-stage
  CoM detection pipeline trained on the last 60 frames of successful 2-prey
  trials: z-score → PCA (20 components) → LDA on top 10 PC scores → logistic
  regression. Stores the LDA decision variable in column 66 of `updated_data`.
  Returns `idx_com` (trials classified as CoM by the methods-text criteria:
  confidence ≥ 0.85 sustained ≥ 30 frames against the eventual outcome,
  preceding any commitment in the chosen direction).

### Kinematics + affordance helpers

- **`get_vel_acc(xy)`** — First and second differences of a position trace.
- **`get_dist(a, b)`** — Euclidean distance between two position traces.
- **`get_angle(self, vel, prey)`** — Heading-relative angle to prey.
- **`get_cosim(u, v)`** — Cosine similarity between two velocity traces.
- **`get_aff(dist, spd_self, spd_prey, val, fps)`** — Affordance / action
  feasibility value for one prey.
- **`get_val(vars{tr}, T)`** — Per-frame value vectors for both prey + diff.
- **`get_reward(vars{tr}, T)`** — Per-frame reward signal.

### Dimensionality analysis

- **`calc_alignment(X, Y, n_pcs)`** — Alignment index: variance of `Y`
  captured by the top `n_pcs` PCs of `X`, normalized by `Y`'s own top-PC
  variance. Method from Elsayed et al., *Nat Commun* 2016 [\[1\]](#references).
- **`tme_fit(X, n_time, n_cond, n_neurons)`** — Fits a Tensor Maximum
  Entropy null model with matched time, condition, and neuron covariances.
  Method from Elsayed & Cunningham, *Nat Neurosci* 2017 [\[2\]](#references).
- **`tme_sample(model)`** — Draws one surrogate dataset from a TME model.
- **`tme_score_eq(...)`** — Score equation used internally by `tme_fit`.

### Spline LNP GLM

The spline-based Poisson LNP fitting + forward-search model selection pipeline
follows Hardcastle et al., *Neuron* 2017 [\[3\]](#references).

- **`spline_1d_(x, knots, tension)`** — Builds a cardinal-spline basis matrix
  for a 1-D predictor.
- **`spline_1d_circ_(...)`** — Circular variant for angular predictors.
- **`spline_1d_plot(params, knots, tension)`** — Fine-grid evaluation of a
  fitted spline for plotting.
- **`compute_test_train_ind_(numFolds, numPts, T)`** — k-fold partition with
  contiguous blocks of length `numPts` so neighboring samples don't leak
  between folds.
- **`fit_model_kfold_(X, spikes, test_ind, train_ind)`** — Fits the Poisson
  GLM with k-fold CV, returns per-fold test log-likelihood and the
  full-data parameter vector.
- **`glm_model_(...)`**, **`compute_llh_(...)`** — Inner optimization
  objective and log-likelihood computation for the Poisson GLM.
- **`bh_fdr(p)`** — Benjamini–Hochberg FDR correction.
- **`bin_mean_sem(x, y, n_bins, lo, hi, dt)`** — Mean and SEM of `y/dt`
  binned by `x`. Used for the empirical tuning curves.
- **`get_matched_smoothing_(...)`** — Width-matched smoothing helper for
  empirical-vs-model tuning comparisons.
- **`example_glm_session32.m`** — Standalone demo script that runs the
  spline LNP pipeline on `sample_cell.mat`.

### Cross-decoding

- **`build_feature_set(psths, updated_data, idx_2prey, smooth_window, neural_lag, capture_radius, mode, edges)`** —
  Constructs the neural feature matrices `X_P1`, `X_P2` (rows = time bins,
  columns = neurons) and discrete label vectors `Y_P1`, `Y_P2` for one chunk
  of 2-prey trials. Trials are assigned to the P1 or P2 set by which prey
  was actually captured (`mode='distance'`) or which was closest
  (`mode='angle'`). `edges` defines the bin edges for the regression target.
- **`run_cross_decoder(X_P1, Y_P1, X_P2, Y_P2, num_bins, min_samples_per_bin)`** —
  Trains a Naive Bayes classifier on P1 data, tests on P2 data, and vice
  versa. Returns per-bin accuracy for both directions.
- **`run_cross_decoder_chunked(psths, updated_data, idx_2prey, smooth_window, neural_lag, capture_radius, mode, edges, num_bins, min_samples_per_bin, n_chunks)`** —
  Splits 2-prey trials into `n_chunks` random groups, runs the full
  build → decode pipeline independently per chunk, and stacks results into
  `[n_chunks × num_bins]` accuracy matrices. The chunks act as
  pseudo-sessions for the SEM band in the plots.

## Sample data

`Sample_data/` ships three files used by `RUN_ME.m`:

- **`Pacman_dacc_session1.mat`** — one session of dACC recordings
  plus behavioral variables. Contains `vars` (cell array, one entry per
  trial, with `self_pos`, `prey_pos`, `valNPCs`, `reward`, etc.) and `psths`
  (cell array, one `[N_neurons × T_frames]` matrix per trial).
- **`aff_cond_avg_data.mat`** — pre-computed condition-averaged firing rates
  `task1` and `task2` in `[n_cond × n_time × N_neurons]` format. Feeds the
  dimensionality analyses (PCA scree, PR, alignment, Procrustes,
  trajectories).
- **`sample_cell.mat`** — `all_var [T × 3]` (reward, relative distance,
  relative velocity) and `spiketrain [T × N]` for the spline LNP demo.

## Notes and caveats

- **Single-session demo, not the full pipeline.** Anything in the paper that
  required pooling across sessions (e.g. leave-one-session-out
  cross-validation, group-level regressions) is approximated here on a
  single session. 
- **CoM hyperparameters.** `f_detect_com.m` uses `N_train = 60`,
  `pca_comps = 20`, `lda_comps = 10`, `conf_thresh = 0.85`,
  `min_duration_frames = 30`. Changing the hyperparameters will change the results.
- **`|LDA| = 0.5` exit threshold** in Section 9 is applied to the raw LDA
  decision variable stored in column 66 of `updated_data`. The constant
  `LDA_EXIT_THR` at the top of the section is the knob to tune if the
  derived exit times look off on a different dataset.
- **Reproducibility seeds.** `rng(42)` is used when subsampling non-CoM
  trials to match the CoM count (per the methods text). `rng(0)` is used by
  `run_cross_decoder_chunked` for the chunk assignment. PCA bootstraps,
  TME surrogates, and split-half noise-ceiling computations do not set
  seeds, so those CIs will vary slightly run to run.

## References

1. Elsayed, G. F., Lara, A. H., Kaufman, M. T., Churchland, M. M., &
   Cunningham, J. P. (2016). Reorganization between preparatory and
   movement population responses in motor cortex. *Nature Communications*,
   7, 13239. <https://www.nature.com/articles/ncomms13239>
   *(Alignment index.)*
2. Elsayed, G. F., & Cunningham, J. P. (2017). Structure in neural
   population recordings: an expected byproduct of simpler phenomena?
   *Nature Neuroscience*, 20(9), 1310–1318.
   <https://www.nature.com/articles/nn.4617>
   *(Tensor Maximum Entropy null model.)*
3. Hardcastle, K., Maheswaranathan, N., Ganguli, S., & Giocomo, L. M.
   (2017). A multiplexed, heterogeneous, and adaptive code for navigation
   in medial entorhinal cortex. *Neuron*, 94(2), 375–387.e7.
   <https://www.cell.com/neuron/fulltext/S0896-6273(17)30237-4>
   *(Spline LNP GLM + forward-search model selection.)*
