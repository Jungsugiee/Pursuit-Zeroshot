%% RUN_ME — Matlab analysis driver (written by Jungsuk)
%
% Worked example of the full analysis pipeline on one representative session.
% Run each %% cell sequentially, or execute the whole script end-to-end.

%% 1. Configuration & File List
clear; clc; close all;

addpath Functions

% Insert the rest of the files here.
files = { ...
    'Sample_data/Pacman_dacc_session1.mat' };


%% Configurations

% parameters
FPS = 60;     
dt = 1 / FPS;   % Time constant
USE_END_WINDOW = false;  % End 1s or Start 1s
smooth_sigma = 3;   % Smooth Bins
soft_norm_const = 5;    % Soft Noramlization Parameter
n_time = 60;  % 60 frames
n_cond = 5;   % Number of Conditions
last_session_H = 5;    % Last Monkey Session

SHOW_FIGURES = true;

% Gaussian kernel for smoothing
x_gauss = -15:15;
gauss_kernel = exp(-x_gauss.^2 / (2*smooth_sigma^2));
gauss_kernel = gauss_kernel / sum(gauss_kernel);

%% Preprocessing for Dimension Analysis
fprintf('\n=== SECTION 1: DATA PROCESSING ===\n');

all_data = struct();
for f_idx = 1:length(files)
    fprintf('Processing session %d / %d\n', f_idx, length(files));
    loaded_data = load(files{f_idx});
    vars = loaded_data.vars;
    psths = loaded_data.psths;
    
    [feature_data, trial_labels, idx_1prey, idx_2prey] = f_process_sess(vars);
    [updated_data, idx_com, model] = f_detect_com(feature_data, trial_labels, idx_2prey);
    
    all_data(f_idx).updated_data = updated_data;
    all_data(f_idx).psths = psths;
    all_data(f_idx).idx_1prey = idx_1prey;
    all_data(f_idx).idx_2prey = idx_2prey;
    all_data(f_idx).idx_com = idx_com;
    all_data(f_idx).trial_labels = trial_labels;
end

fprintf('Data processing complete. %d sessions loaded.\n', length(all_data));

%% Neural Dimensionality Analysis
%
% Fig 1. Scree plot
% Fig 2. Participation Ratio
% Fig 3. Alignment Index
% Fig 4. Procrustes Analysis
% Fig 5. Trajectories
%
% Loaded Data is seperated by condition (Task 1 vs. Task 2) 
% Format is C (condition) x T (time) x N (neuron)

load("Sample_data/aff_cond_avg_data.mat");

[n_cond, n_time, N_neurons] = size(task1);
fprintf('Data loaded: %d conditions, %d time bins, %d neurons\n', n_cond, n_time, N_neurons);

n_samples = n_time * n_cond;
ca_affp1_z = zeros(n_samples, N_neurons);
ca_affp2_z = zeros(n_samples, N_neurons);
ca_affp2_z_uncentered = zeros(n_samples, N_neurons);

for n = 1:N_neurons
    mat_1 = squeeze(task1(:, :, n))';   % T x C
    mat_2 = squeeze(task2(:, :, n))';   % T x C

    comb = [mat_2(:); mat_1(:)];
    mu = mean(comb, 'omitnan');
    rng_val = range(comb);
    if rng_val == 0; rng_val = 1; end

    mat_2_norm = (mat_2 - mu) / (rng_val + soft_norm_const);
    mat_1_norm = (mat_1 - mu) / (rng_val + soft_norm_const);

    ca_affp2_z_uncentered(:, n) = mat_2_norm(:);

    mean_across_conds_1 = mean(mat_1_norm, 2);
    mean_across_conds_2 = mean(mat_2_norm, 2);
    mat_1_centered = mat_1_norm - mean_across_conds_1;
    mat_2_centered = mat_2_norm - mean_across_conds_2;

    ca_affp1_z(:, n) = mat_1_centered(:);
    ca_affp2_z(:, n) = mat_2_centered(:);
end

fprintf('Preprocessing complete. Data matrices: [%d x %d]\n', size(ca_affp1_z));

%% Figure 1
fprintf('\n=== (1) PCA + SCREE PLOT ===\n');

[~, a_score1, ~, ~, a_exp1] = pca(ca_affp1_z);
[~, a_score2, ~, ~, a_exp2] = pca(ca_affp2_z);

cum_sum_p1 = cumsum(a_exp1);
cum_sum_p2 = cumsum(a_exp2);

n_bootstrap_pca = 100;
alpha_ci = 0.05;

fprintf('Bootstrapping P1 variance explained (%d iterations)...\n', n_bootstrap_pca);
boot_cumvar_p1 = zeros(n_bootstrap_pca, length(a_exp1));
for b = 1:n_bootstrap_pca
    boot_idx = randi(n_samples, n_samples, 1);
    [~, ~, ~, ~, boot_exp] = pca(ca_affp1_z(boot_idx, :));
    boot_cumvar_p1(b, :) = cumsum(boot_exp);
end

fprintf('Bootstrapping P2 variance explained (%d iterations)...\n', n_bootstrap_pca);
boot_cumvar_p2 = zeros(n_bootstrap_pca, length(a_exp2));
for b = 1:n_bootstrap_pca
    boot_idx = randi(n_samples, n_samples, 1);
    [~, ~, ~, ~, boot_exp] = pca(ca_affp2_z(boot_idx, :));
    boot_cumvar_p2(b, :) = cumsum(boot_exp);
end

ci_low_p1  = prctile(boot_cumvar_p1, 100 * alpha_ci/2, 1);
ci_high_p1 = prctile(boot_cumvar_p1, 100 * (1 - alpha_ci/2), 1);
ci_low_p2  = prctile(boot_cumvar_p2, 100 * alpha_ci/2, 1);
ci_high_p2 = prctile(boot_cumvar_p2, 100 * (1 - alpha_ci/2), 1);

y_p1 = [0; cum_sum_p1];
y_p2 = [0; cum_sum_p2];
ci_low_p1  = [0, ci_low_p1];
ci_high_p1 = [0, ci_high_p1];
ci_low_p2  = [0, ci_low_p2];
ci_high_p2 = [0, ci_high_p2];

max_PCs = min(50, length(a_exp1));
x_full = 0:length(a_exp1);
inds = 1:(max_PCs + 1);

k1_90 = find(cum_sum_p1 >= 90, 1, 'first');
k2_90 = find(cum_sum_p2 >= 90, 1, 'first');

figure('Color', 'w', 'Position', [100, 100, 700, 500]);
hold on;
col_p1 = [0 0 1];
col_p2 = [1 0 0];

fill([x_full(inds), fliplr(x_full(inds))], ...
     [ci_low_p1(inds), fliplr(ci_high_p1(inds))], ...
     col_p1, 'FaceAlpha', 0.2, 'EdgeColor', 'none');
fill([x_full(inds), fliplr(x_full(inds))], ...
     [ci_low_p2(inds), fliplr(ci_high_p2(inds))], ...
     col_p2, 'FaceAlpha', 0.2, 'EdgeColor', 'none');

plot(x_full(inds), y_p1(inds), '-', 'Color', col_p1, 'LineWidth', 2.5);
plot(x_full(inds), y_p2(inds), '-', 'Color', col_p2, 'LineWidth', 2.5);

yline(90, '--', 'Color', [0.5 0.5 0.5], 'LineWidth', 1.5, 'HandleVisibility', 'off');
line([k1_90 k1_90], [0 90], 'Color', col_p1, 'LineStyle', '--', 'LineWidth', 1, 'HandleVisibility', 'off');
line([k2_90 k2_90], [0 90], 'Color', col_p2, 'LineStyle', '--', 'LineWidth', 1, 'HandleVisibility', 'off');

xlabel('Number of PCs');
ylabel('Cumulative Variance Explained (%)');
title('PCA Scree Plot');
legend({'', '', 'P1 (1-prey)', 'P2 (2-prey)'}, 'Location', 'southeast');
xlim([0 max_PCs]);
ylim([0 100]);
box off; grid off;

fprintf('P1: %d PCs for 90%% variance\n', k1_90);
fprintf('P2: %d PCs for 90%% variance\n', k2_90);

%% Figure 2

fprintf('\n=== (2) PARTICIPATION RATIO ===\n');

n_bootstrap = 100;

cov1 = cov(ca_affp1_z);
cov2 = cov(ca_affp2_z);
lam1 = sort(eig(cov1), 'descend');
lam2 = sort(eig(cov2), 'descend');
lam1 = lam1(lam1 > 1e-5);
lam2 = lam2(lam2 > 1e-5);
PR_1 = (sum(lam1)^2) / sum(lam1.^2);
PR_2 = (sum(lam2)^2) / sum(lam2.^2);

n_obs1 = size(ca_affp1_z, 1);
n_obs2 = size(ca_affp2_z, 1);
PR_boot1 = zeros(n_bootstrap, 1);
PR_boot2 = zeros(n_bootstrap, 1);

fprintf('Bootstrapping PR (%d iterations)...\n', n_bootstrap);
for i = 1:n_bootstrap
    idx1 = randi(n_obs1, n_obs1, 1);
    idx2 = randi(n_obs2, n_obs2, 1);
    cov_boot1 = cov(ca_affp1_z(idx1, :));
    cov_boot2 = cov(ca_affp2_z(idx2, :));
    lam_boot1 = sort(eig(cov_boot1), 'descend');
    lam_boot2 = sort(eig(cov_boot2), 'descend');
    lam_boot1 = lam_boot1(lam_boot1 > 1e-6);
    lam_boot2 = lam_boot2(lam_boot2 > 1e-6);
    PR_boot1(i) = (sum(lam_boot1)^2) / sum(lam_boot1.^2);
    PR_boot2(i) = (sum(lam_boot2)^2) / sum(lam_boot2.^2);
end

CI_1 = prctile(PR_boot1, [2.5, 97.5]);
CI_2 = prctile(PR_boot2, [2.5, 97.5]);

figure('Color', 'w', 'Position', [100, 100, 400, 500]);
hold on;
colors = [0 0 1; 1 0 0];
b = bar(1:2, [PR_1, PR_2], 0.6, 'FaceColor', 'flat', 'EdgeColor', 'none');
b.CData(1, :) = colors(1, :);
b.CData(2, :) = colors(2, :);
err_low  = [PR_1 - CI_1(1), PR_2 - CI_2(1)];
err_high = [CI_1(2) - PR_1, CI_2(2) - PR_2];
errorbar(1:2, [PR_1, PR_2], err_low, err_high, 'k', 'LineStyle', 'none', 'LineWidth', 2, 'CapSize', 10);
set(gca, 'XTick', [1 2], 'XTickLabel', {'P1', 'P2'});
ylabel('Participation Ratio');
title('Participation Ratio');
ylim([0, max([CI_1(2), CI_2(2)]) * 1.2]);
xlim([0.4 2.6]);
box off; grid off;

fprintf('P1 PR [95%% CI]: %.4f [%.4f, %.4f]\n', PR_1, CI_1(1), CI_1(2));
fprintf('P2 PR [95%% CI]: %.4f [%.4f, %.4f]\n', PR_2, CI_2(1), CI_2(2));

%% Alignment Index
fprintf('\n=== (3) ALIGNMENT INDEX (P2 -> P1) ===\n');

num_PCs = 10;
n_surrogates = 1000;

actual_align = calc_alignment(ca_affp1_z, ca_affp2_z, num_PCs);

n_neurons = size(ca_affp2_z, 2);
model_tme = tme_fit(ca_affp2_z_uncentered, n_time, n_cond, n_neurons);

surr_vals = zeros(n_surrogates, 1);
fprintf('Generating %d TME surrogates...\n', n_surrogates);
parfor i = 1:n_surrogates
    X_surr = tme_sample(model_tme);
    X_surr_3d = reshape(X_surr, [n_time, n_cond, n_neurons]);
    X_surr_3d = X_surr_3d - mean(X_surr_3d, 2);
    X_surr = reshape(X_surr_3d, [n_time * n_cond, n_neurons]);
    surr_vals(i) = calc_alignment(ca_affp1_z, X_surr, num_PCs);
end

mu_null = mean(surr_vals);
sd_null = std(surr_vals);
z_score = (actual_align - mu_null) / sd_null;

p_val = normcdf(-z_score);
if p_val == 0
    log10_p = -0.5*z_score^2*log10(exp(1)) - 0.5*log10(2*pi) - log10(z_score);
else
    log10_p = log10(p_val);
end

fprintf('Computing noise ceiling (100 split-half iterations)...\n');
n_splits = 100;
rng(42);
ceil_vals = zeros(n_splits, 1);
half_size = floor(n_neurons / 2);
for s = 1:n_splits
    perm = randperm(n_neurons);
    idx_A = perm(1:half_size);
    idx_B = perm(half_size+1:2*half_size);
    align_A = calc_alignment(ca_affp1_z(:, idx_A), ca_affp2_z(:, idx_A), num_PCs);
    align_B = calc_alignment(ca_affp1_z(:, idx_B), ca_affp2_z(:, idx_B), num_PCs);
    ceil_vals(s) = mean([align_A, align_B]);
end
noise_ceil = mean(ceil_vals);

figure('Color', 'w', 'Position', [100, 100, 400, 500]);
hold on;
bar(1, actual_align, 0.6, 'FaceColor', 'r', 'EdgeColor', 'none');
bar(2, mu_null, 0.6, 'FaceColor', [0.6 0.6 0.6], 'EdgeColor', 'none');
errorbar(2, mu_null, sd_null, 'k', 'LineWidth', 2, 'CapSize', 10);
set(gca, 'XTick', [1 2], 'XTickLabel', {'Data', 'TME Null'});
ylabel('Alignment Index');
title('Alignment Index (P2 \rightarrow P1)');
legend({'Data', 'Null'}, 'Location', 'northeast');
ylim([0 1]);
xlim([0.4 2.6]);
box off; grid off;

fprintf('Actual alignment: %.4f\n', actual_align);
fprintf('Null (Mean +/- SD): %.4f +/- %.4f\n', mu_null, sd_null);
fprintf('Z-score: %.4f\n', z_score);
if p_val == 0
    fprintf('P-value: 10^%.1f (underflows double precision)\n', log10_p);
else
    fprintf('P-value: %.2e\n', p_val);
end
fprintf('Noise ceiling: %.4f +/- %.4f\n', noise_ceil, std(ceil_vals));

%% Procrustes Disparity
fprintf('\n=== (4) PROCRUSTES DISPARITY ===\n');

num_PCs_proc = 10;
n_surr_proc = 1000;

X_target = a_score1(:, 1:num_PCs_proc);
Y_source = a_score2(:, 1:num_PCs_proc);
[d_real, ~] = procrustes(X_target, Y_source, 'Scaling', true);

fprintf('Actual Procrustes Disparity: %.4f\n', d_real);

model_proc = tme_fit(Y_source, n_time, n_cond, num_PCs_proc);

d_null = zeros(n_surr_proc, 1);
fprintf('Generating %d TME surrogates for Procrustes...\n', n_surr_proc);
parfor i = 1:n_surr_proc
    Y_surr = tme_sample(model_proc);
    [d_surr, ~] = procrustes(X_target, Y_surr, 'Scaling', true);
    d_null(i) = d_surr;
end

mu_null_proc = mean(d_null);
sd_null_proc = std(d_null);
z_proc = (d_real - mu_null_proc) / sd_null_proc;
p_proc = normcdf(z_proc);
if p_proc == 0
    log10_p_proc = -0.5*z_proc^2*log10(exp(1)) - 0.5*log10(2*pi) - log10(abs(z_proc));
else
    log10_p_proc = log10(p_proc);
end

figure('Color', 'w', 'Position', [100, 100, 400, 500]);
hold on;
bar(1, d_real, 0.6, 'FaceColor', 'r', 'EdgeColor', 'none');
bar(2, mu_null_proc, 0.6, 'FaceColor', [0.6 0.6 0.6], 'EdgeColor', 'none');
errorbar(2, mu_null_proc, sd_null_proc, 'k', 'LineWidth', 2, 'CapSize', 15);
set(gca, 'XTick', [1 2], 'XTickLabel', {'Data', 'TME Null'});
ylabel('Procrustes Disparity');
title('Procrustes Analysis');
ylim([0 1.0]);
xlim([0.4 2.6]);
box off; grid off;

fprintf('Real disparity: %.4f\n', d_real);
fprintf('Null disparity (Mean +/- SD): %.4f +/- %.4f\n', mu_null_proc, sd_null_proc);
fprintf('Z-score: %.4f\n', z_proc);
if p_proc == 0
    fprintf('P-value: 10^%.1f (underflows double precision)\n', log10_p_proc);
else
    fprintf('P-value: %.2e\n', p_proc);
end

%% PCA Trajectory
fprintf('\n=== (5) PCA TRAJECTORY PLOTS ===\n');

t_range = 1:min(n_time, 30);

a_score1_3d = reshape(a_score1, [n_time, n_cond, size(a_score1, 2)]);
a_score2_3d = reshape(a_score2, [n_time, n_cond, size(a_score2, 2)]);

p1_colors = [
    0.00 0.20 0.60;
    0.10 0.35 0.75;
    0.30 0.55 0.90;
    0.55 0.75 0.97;
    0.80 0.90 1.00
];

p2_colors = [
    0.65 0.00 0.00;
    0.80 0.15 0.15;
    0.90 0.40 0.40;
    0.97 0.65 0.65;
    1.00 0.85 0.85
];

figure('Color', 'w', 'Position', [100, 600, 600, 600]);
hold on;
pc1_all = [];
pc2_all = [];
for c = 1:n_cond
    pc2 = a_score1_3d(t_range, c, 2);
    pc1 = a_score1_3d(t_range, c, 1);
    color_idx = min(c, size(p1_colors, 1));
    plot(pc2, pc1, 'LineWidth', 2, 'Color', p1_colors(color_idx, :));
    plot(pc2(1), pc1(1), 'o', 'MarkerFaceColor', 'g', 'MarkerEdgeColor', 'k', 'MarkerSize', 8);
    plot(pc2(end), pc1(end), 's', 'MarkerFaceColor', 'r', 'MarkerEdgeColor', 'k', 'MarkerSize', 8);
    pc1_all = [pc1_all; pc1(:)];
    pc2_all = [pc2_all; pc2(:)];
end
x_pad = 0.05 * max(range(pc2_all), eps);
y_pad = 0.05 * max(range(pc1_all), eps);
xlim([min(pc2_all) - x_pad, max(pc2_all) + x_pad]);
ylim([min(pc1_all) - y_pad, max(pc1_all) + y_pad]);
xlabel('PC2'); ylabel('PC1');
title('P1 (1-Prey) Trajectories');
box off; grid off;

figure('Color', 'w', 'Position', [750, 600, 600, 600]);
hold on;
pc1_all = [];
pc2_all = [];
for c = 1:n_cond
    pc2 = a_score2_3d(t_range, c, 2);
    pc1 = a_score2_3d(t_range, c, 1);
    color_idx = min(c, size(p2_colors, 1));
    plot(pc2, pc1, 'LineWidth', 2, 'Color', p2_colors(color_idx, :));
    plot(pc2(1), pc1(1), 'o', 'MarkerFaceColor', 'g', 'MarkerEdgeColor', 'k', 'MarkerSize', 8);
    plot(pc2(end), pc1(end), 's', 'MarkerFaceColor', 'b', 'MarkerEdgeColor', 'k', 'MarkerSize', 8);
    pc1_all = [pc1_all; pc1(:)];
    pc2_all = [pc2_all; pc2(:)];
end
x_pad = 0.05 * max(range(pc2_all), eps);
y_pad = 0.05 * max(range(pc1_all), eps);
xlim([min(pc2_all) - x_pad, max(pc2_all) + x_pad]);
ylim([min(pc1_all) - y_pad, max(pc1_all) + y_pad]);
xlabel('PC2'); ylabel('PC1');
title('P2 (2-Prey) Trajectories');
box off; grid off;

fprintf('Trajectory plots complete.\n');

%% Spline LNP model
data_name = 'sample_cell.mat';

candidate_dirs = {};
mp = mfilename('fullpath');
if ~isempty(mp)
    candidate_dirs{end+1} = fileparts(mp);
end

wp = which(mfilename);
if ~isempty(wp)
    candidate_dirs{end+1} = fileparts(wp);
end
candidate_dirs{end+1} = pwd;

project_dir = '';
for ii = 1:numel(candidate_dirs)
    d = candidate_dirs{ii};
    if ~isempty(d) && isfolder(fullfile(d, 'Sample_data'))
        project_dir = d;
        break;
    end
end
if isempty(project_dir)
    project_dir = candidate_dirs{1};
end

data_file = fullfile(project_dir, 'Sample_data', data_name);

fprintf('Project dir : %s\n', project_dir);
fprintf('Data file   : %s\n', data_file);

%% 1. Parameters
min_spike_threshold = 500;
dt          = 0.05;
tension     = 0.5;
numFolds    = 10;
numPts      = 3 * round(1/dt);
n_knots     = 5;
num_emp_bins = 5;

model_combos = {[1], [2], [3], [1,2], [1,3], [2,3], [1,2,3]};
combo_names  = {'R','D','V','RD','RV','DV','RDV'};
var_names    = {'Reward','Rel-Distance','Rel-Velocity'};

%% 2. Load session
assert(exist(data_file, 'file') == 2, 'Missing input: %s', data_file);
S = load(data_file);
assert(isfield(S, 'all_var') && isfield(S, 'spiketrain'), ...
    'Input .mat must contain all_var [T x 3] and spiketrain [T x N].');

all_var    = S.all_var;
spiketrain = S.spiketrain;

spike_counts  = sum(spiketrain, 1);
good_neurons  = spike_counts >= min_spike_threshold;
spiketrain    = spiketrain(:, good_neurons);
n_neurons     = size(spiketrain, 2);
T_len         = size(all_var, 1);
fprintf('Loaded %s: T = %d bins, neurons after threshold = %d\n', data_name, T_len, n_neurons);
assert(n_neurons > 0, 'No neurons passed the spike-count threshold.');

%% 3. Build spline bases
rew_data = all_var(:, 1);
dis_data = all_var(:, 2);
vel_data = all_var(:, 3);

rew_pad  = max(0.05*range(rew_data), 0.05);
rew_vec  = linspace(min(rew_data) - rew_pad, max(rew_data) + rew_pad, n_knots);
dis_vec  = linspace(min(dis_data) - 0.1,     max(dis_data) + 0.1,     n_knots);
vel_vec  = linspace(min(vel_data) - 0.1,     max(vel_data) + 0.1,     n_knots);

A = cell(1, 3);
A{1} = spline_1d_(rew_data, rew_vec, tension);
A{2} = spline_1d_(dis_data, dis_vec, tension);
A{3} = spline_1d_(vel_data, vel_vec, tension);
n_basis_cols = [size(A{1}, 2), size(A{2}, 2), size(A{3}, 2)];
knots = {rew_vec, dis_vec, vel_vec};

%% 4. CV partition
[train_ind, test_ind] = compute_test_train_ind_(numFolds, numPts, T_len);

%% 5. Fit all 7 models per neuron, run forward search, per-var contribution p
models       = cell(7, n_neurons);
test_llh     = zeros(7, n_neurons);
llh_per_fold = cell(n_neurons, 1);
best_idx     = zeros(n_neurons, 1);
p_values     = nan(n_neurons, 1);
p_var        = nan(n_neurons, 3);

reduced_for_var = [6, 5, 4];   % full RDV vs leave-one-out: R->DV, D->RV, V->RD

for n = 1:n_neurons
    spikes  = spiketrain(:, n);
    lpf     = zeros(7, numFolds);
    for m = 1:7
        var_idx = model_combos{m};
        X = ones(T_len, 1);
        for v = 1:length(var_idx)
            X = [X, A{var_idx(v)}];
        end
        [testFit, ~, param] = fit_model_kfold_(X, spikes, test_ind, train_ind);
        models{m, n}.param   = param;
        models{m, n}.var_idx = var_idx;
        test_llh(m, n)       = mean(testFit);
        lpf(m, :)            = testFit;
    end
    llh_per_fold{n} = lpf;

    bidx = 0; cur_p = 1.0;
    [max_single, best_single] = max(mean(lpf(1:3, :), 2));
    [h1, p1] = ttest(lpf(best_single, :), 0, 'Tail', 'right', 'Alpha', 0.05);
    if h1 && max_single > 0
        bidx = best_single; cur_p = p1;
        cand_d = find(cellfun(@(x) ismember(best_single, x) && numel(x)==2, model_combos));
        [~, rel] = max(mean(lpf(cand_d, :), 2));
        best_d = cand_d(rel);
        [h2, p2] = ttest(lpf(best_d, :), lpf(bidx, :), 'Tail', 'right', 'Alpha', 0.05);
        if h2
            bidx = best_d; cur_p = p2;
            [h3, p3] = ttest(lpf(7, :), lpf(bidx, :), 'Tail', 'right', 'Alpha', 0.05);
            if h3, bidx = 7; cur_p = p3; end
        end
    end
    best_idx(n) = bidx;
    p_values(n) = cur_p;

    for vIdx = 1:3
        r_idx = reduced_for_var(vIdx);
        [~, pv] = ttest(lpf(7, :), lpf(r_idx, :), 'Tail', 'right', 'Alpha', 0.05);
        if isnan(pv), pv = 1.0; end
        p_var(n, vIdx) = pv;
    end
end
fprintf('Forward search: %d / %d neurons significantly tuned.\n', sum(best_idx > 0), n_neurons);

%% 6. Fisher's combined p across variables -> BH-FDR -> q-values
p_fisher = nan(n_neurons, 1);
for n = 1:n_neurons
    pv = p_var(n, :);
    pv = pv(~isnan(pv));
    pv(pv <= 0) = eps;
    if isempty(pv)
        p_fisher(n) = 1;
    else
        chi2 = -2 * sum(log(pv));
        p_fisher(n) = 1 - chi2cdf(chi2, 2*length(pv));
    end
end
q_vals = bh_fdr(p_fisher);

%% 7. Pick example neuron and compute empirical tuning curves
candidates = find(best_idx > 0);
assert(~isempty(candidates), 'No tuned neurons found in this session.');
[~, ord] = sort(q_vals(candidates), 'ascend');
pick = candidates(ord(1));
fprintf('Example neuron: cell %d (best model = %s, q = %.3g)\n', ...
        pick, combo_names{best_idx(pick)}, q_vals(pick));

spikes = spiketrain(:, pick);

rew_unique = unique(rew_data);
emp_rew = zeros(numel(rew_unique), 1);
sem_rew = zeros(numel(rew_unique), 1);
for ru = 1:numel(rew_unique)
    sel = (rew_data == rew_unique(ru));
    sp  = spikes(sel);
    emp_rew(ru) = mean(sp) / dt;
    if numel(sp) > 1, sem_rew(ru) = std(sp)/sqrt(numel(sp)) / dt; end
end
[emp_dis, sem_dis] = bin_mean_sem(dis_data, spikes, num_emp_bins, min(dis_data), max(dis_data), dt);
[emp_vel, sem_vel] = bin_mean_sem(vel_data, spikes, num_emp_bins, min(vel_data), max(vel_data), dt);

emp_x = cell(1, 3);
emp_x{1} = rew_unique(:)';
edges_d = linspace(min(dis_data), max(dis_data), num_emp_bins + 1);
edges_v = linspace(min(vel_data), max(vel_data), num_emp_bins + 1);
emp_x{2} = (edges_d(1:end-1) + edges_d(2:end)) / 2;
emp_x{3} = (edges_v(1:end-1) + edges_v(2:end)) / 2;
empirical = {emp_rew, emp_dis, emp_vel};
emp_sem   = {sem_rew, sem_dis, sem_vel};

%% 8. LNP (full RDV) prediction at the same bin centers
params_full = models{7, pick}.param;
b0          = params_full(1);
param_rest  = params_full(2:end);
offsets     = [0, cumsum(n_basis_cols)];

log_y_bin = cell(1, 3);
log_y_avg = zeros(1, 3);
for v = 1:3
    pv = param_rest(offsets(v)+1 : offsets(v+1));
    [yy_smooth, ~] = spline_1d_plot(pv, knots{v}, tension);
    log_y_avg(v) = log(mean(exp(yy_smooth)));

    xc = emp_x{v}(:);
    lo = knots{v}(1) + 1e-6;  hi = knots{v}(end) - 1e-6;
    xc_clamped = min(max(xc, lo), hi);
    B = spline_1d_(xc_clamped, knots{v}, tension);
    log_y_bin{v} = (B * pv(:))';
end

fr_model = cell(1, 3);
for v = 1:3
    other = setdiff(1:3, v);
    fr_model{v} = exp(b0) * exp(log_y_bin{v}) * prod(exp(log_y_avg(other))) / dt;
end

%% 9. Plot 3-panel example tuning figure
fig = figure('Color', 'w', 'Position', [100 100 1100 320]);
for v = 1:3
    subplot(1, 3, v); hold on;
    xv = emp_x{v}(:)';
    ev = empirical{v}(:)';
    sv = emp_sem{v}(:)';
    errorbar(xv, ev, sv, 'k-o', 'LineWidth', 1.6, 'MarkerSize', 6, ...
             'MarkerFaceColor', 'k', 'CapSize', 5);
    plot(xv, fr_model{v}, 'r-o', 'LineWidth', 1.8, 'MarkerSize', 6, ...
         'MarkerFaceColor', 'r');
    box off;
    xlabel(var_names{v});
    if v == 1
        ylabel('FR (sp/s)');
        set(gca, 'XTick', xv);
        legend({'Empirical \pm SEM', 'LNP fit'}, 'Location', 'best', 'Box', 'off');
    end
    if numel(xv) > 1
        pad = 0.05 * (max(xv) - min(xv) + eps);
        xlim([min(xv)-pad, max(xv)+pad]);
    end
    title(var_names{v});
    hold off;
end
[~, session_tag] = fileparts(data_name);
sgtitle(sprintf('%s, cell %d -- best model: %s,  q = %.3g', ...
                session_tag, pick, combo_names{best_idx(pick)}, q_vals(pick)));

%% Cross-decoding of prey distance and angle (single session)
fprintf('\n=== (6) CROSS-DECODER (DISTANCE + ANGLE) ===\n');

% Reuse already-processed session from Section 1 (all_data).
cd_sess   = 1;
cd_psths  = all_data(cd_sess).psths;
cd_upd    = all_data(cd_sess).updated_data;
cd_idx_2prey = all_data(cd_sess).idx_2prey;
fprintf('  %d 1-prey | %d 2-prey (session %d)\n', ...
    numel(all_data(cd_sess).idx_1prey), numel(cd_idx_2prey), cd_sess);

CAPTURE_RADIUS      = 100;
MAX_DIST            = 800;
MIN_DIST_OFFSET     = 20;
NUM_BINS_D          = 10;
MIN_SAMPLES_PER_BIN = 10;
SMOOTH_WINDOW       = 5;
NEURAL_LAG          = 0;
N_CHUNKS            = 5;

log_edges = logspace(log10(MIN_DIST_OFFSET), log10(MAX_DIST), NUM_BINS_D + 1);
log_edges(1) = 0;
bin_centers_d = (log_edges(1:end-1) + log_edges(2:end)) / 2;
chance_d = (1/NUM_BINS_D) * 100;

[acc_P1toP2_d, acc_P2toP1_d] = run_cross_decoder_chunked( ...
    cd_psths, cd_upd, cd_idx_2prey, ...
    SMOOTH_WINDOW, NEURAL_LAG, CAPTURE_RADIUS, ...
    'distance', log_edges, NUM_BINS_D, MIN_SAMPLES_PER_BIN, N_CHUNKS);

fprintf('[Distance] chunked into %d pseudo-sessions.\n', N_CHUNKS);

NUM_BINS_A = 18;
lin_edges  = linspace(0, 2*pi, NUM_BINS_A + 1);
bin_centers_a = (lin_edges(1:end-1) + lin_edges(2:end)) / 2;
chance_a   = (1/NUM_BINS_A) * 100;

[acc_P1toP2_a, acc_P2toP1_a] = run_cross_decoder_chunked( ...
    cd_psths, cd_upd, cd_idx_2prey, ...
    SMOOTH_WINDOW, NEURAL_LAG, CAPTURE_RADIUS, ...
    'angle', lin_edges, NUM_BINS_A, MIN_SAMPLES_PER_BIN, N_CHUNKS);

fprintf('[Angle]    chunked into %d pseudo-sessions.\n', N_CHUNKS);

%% Cross-decoding plots
% Inlined from plot_cross_decoding. Loops over the two readouts
% (Distance, Angle) so both panels share one block of plotting code.
cd_plots = { ...
    struct('acc_A', acc_P1toP2_d, 'acc_B', acc_P2toP1_d, ...
           'bin_centers', bin_centers_d, 'chance', chance_d, ...
           'xlab', 'Distance (px)', 'xlims', [14 600], 'ttl', 'Distance'), ...
    struct('acc_A', acc_P1toP2_a, 'acc_B', acc_P2toP1_a, ...
           'bin_centers', bin_centers_a, 'chance', chance_a, ...
           'xlab', 'Angle (rad)', 'xlims', [0 2*pi], 'ttl', 'Angle') ...
};

for cp = 1:numel(cd_plots)
    P = cd_plots{cp};
    acc_A = P.acc_A;  acc_B = P.acc_B;
    bin_centers = P.bin_centers;  chance_level = P.chance;
    xlab = P.xlab;  xlims = P.xlims;  ttl = P.ttl;

    mu_A = mean(acc_A, 1, 'omitnan') * 100;
    se_A = (std(acc_A, 0, 1, 'omitnan') ./ sqrt(sum(~isnan(acc_A), 1))) * 100;
    mu_B = mean(acc_B, 1, 'omitnan') * 100;
    se_B = (std(acc_B, 0, 1, 'omitnan') ./ sqrt(sum(~isnan(acc_B), 1))) * 100;

    col_A = [0 0 1];
    col_B = [1 0 0];

    figure('Color', 'w', 'Position', [100 100 700 500]); hold on;

    valid_A = ~isnan(mu_A);
    valid_B = ~isnan(mu_B);

    x_fine = linspace(min(bin_centers), max(bin_centers), 500);

    if any(valid_A) && sum(valid_A) > 1
        mu_A_smooth = interp1(bin_centers(valid_A), mu_A(valid_A), x_fine, 'pchip', 'extrap');
        se_A_smooth = interp1(bin_centers(valid_A), se_A(valid_A), x_fine, 'pchip', 'extrap');
        mu_A_smooth = min(max(mu_A_smooth, 0), 100);
        se_A_smooth = max(se_A_smooth, 0);
        fill([x_fine, fliplr(x_fine)], ...
             [min(mu_A_smooth + se_A_smooth, 100), fliplr(max(mu_A_smooth - se_A_smooth, 0))], ...
             col_A, 'FaceAlpha', 0.2, 'EdgeColor', 'none');
        plot(x_fine, mu_A_smooth, '-', 'Color', col_A, 'LineWidth', 2.5);
    end

    if any(valid_B) && sum(valid_B) > 1
        mu_B_smooth = interp1(bin_centers(valid_B), mu_B(valid_B), x_fine, 'pchip', 'extrap');
        se_B_smooth = interp1(bin_centers(valid_B), se_B(valid_B), x_fine, 'pchip', 'extrap');
        mu_B_smooth = min(max(mu_B_smooth, 0), 100);
        se_B_smooth = max(se_B_smooth, 0);
        fill([x_fine, fliplr(x_fine)], ...
             [min(mu_B_smooth + se_B_smooth, 100), fliplr(max(mu_B_smooth - se_B_smooth, 0))], ...
             col_B, 'FaceAlpha', 0.2, 'EdgeColor', 'none');
        plot(x_fine, mu_B_smooth, '-', 'Color', col_B, 'LineWidth', 2.5);
    end

    yline(chance_level, '--k', 'LineWidth', 1.5);
    xlim(xlims); ylim([0 100]);
    xlabel(xlab, 'FontSize', 12);
    ylabel('Decoding Accuracy (%)', 'FontSize', 12);
    title(sprintf('%s Decoding', ttl), 'FontSize', 14);
    grid off; box off;
    set(gca, 'LineWidth', 1, 'FontSize', 11);
end

%% Change-of-Mind: per-trial exit event + behavioral covariates
fprintf('\n=== (7) CoM ANALYSIS (Figs 5g, 5h, 5j, 5k) ===\n');

com_sess = 1;
com_psths    = all_data(com_sess).psths;
com_updated  = all_data(com_sess).updated_data;
com_idx_2p   = all_data(com_sess).idx_2prey;
com_idx_1p   = all_data(com_sess).idx_1prey;
com_idx_com  = all_data(com_sess).idx_com;
com_labels   = all_data(com_sess).trial_labels;

% Parameters from methods text
PRE_FRAMES    = 48;
POST_FRAMES   = 24;
WIN_LEN       = PRE_FRAMES + POST_FRAMES + 1;
INIT_FRAC     = 0.25;
INIT_MAX      = 60;
LDA_EXIT_THR  = 0.5;
SMOOTH_SIGMA  = 10;
SMOOTH_WIN    = 61;
RNG_SUBSAMPLE = 42;

n2 = numel(com_idx_2p);
exit_frames  = nan(n2, 1);
init_sign    = zeros(n2, 1);
is_com_trial = false(n2, 1);

for k = 1:n2
    tr = com_idx_2p(k);
    if com_labels(tr) == 0, continue; end
    behav = com_updated{tr};
    if isempty(behav) || size(behav, 2) < 66, continue; end

    T = size(behav, 1);
    lda_trace = behav(:, 66);

    init_win = min(round(INIT_FRAC * T), INIT_MAX);
    init_lda = lda_trace(1:init_win);
    init_lda = init_lda(~isnan(init_lda));
    if isempty(init_lda), continue; end
    init_sign(k) = sign(mean(init_lda));
    if init_sign(k) == 0, continue; end

    away = (-init_sign(k) * lda_trace) > LDA_EXIT_THR;
    away(1:init_win) = false;
    ex = find(away, 1, 'first');
    if ~isempty(ex), exit_frames(k) = ex; end

    is_com_trial(k) = ismember(tr, com_idx_com);
end

fprintf('  Successful 2-prey trials: %d | CoM: %d | with exit event: %d\n', ...
    sum(com_labels(com_idx_2p) > 0), sum(is_com_trial), sum(~isnan(exit_frames)));

%% Neural alignment for CoM trials (single session)
has_exit  = ~isnan(exit_frames);
com_in    = find(is_com_trial & has_exit);
noncom_in = find(~is_com_trial & has_exit & (com_labels(com_idx_2p) > 0));

n_com = numel(com_in);
rng(RNG_SUBSAMPLE);
if numel(noncom_in) > n_com
    noncom_in = noncom_in(randperm(numel(noncom_in), n_com));
end
fprintf('  Neural alignment: %d CoM, %d non-CoM (subsampled)\n', n_com, numel(noncom_in));

% Session-wide z-score per neuron (across all 1-prey + 2-prey trials)
concat_psth = [];
all_sess_trials = [com_idx_1p; com_idx_2p];
for k = 1:numel(all_sess_trials)
    n = com_psths{all_sess_trials(k)};
    if ~isempty(n), concat_psth = [concat_psth, n]; end %#ok<AGROW>
end
mu_neur = mean(concat_psth, 2, 'omitnan');
sd_neur = std(concat_psth, 0, 2, 'omitnan');
sd_neur(sd_neur == 0) = 1;

% Gaussian smoothing kernel: sigma = 10 frames, window = 61 frames
gx = -(SMOOTH_WIN-1)/2 : (SMOOTH_WIN-1)/2;
gk = exp(-gx.^2 / (2 * SMOOTH_SIGMA^2));
gk = gk / sum(gk);

N_neurons = size(com_psths{com_idx_2p(1)}, 1);
sel_idx   = [com_in; noncom_in];
sel_lab   = [true(numel(com_in),1); false(numel(noncom_in),1)];

X_aligned = nan(numel(sel_idx), WIN_LEN, N_neurons);
for j = 1:numel(sel_idx)
    k  = sel_idx(j);
    tr = com_idx_2p(k);
    ex = exit_frames(k);
    nd = com_psths{tr};
    if isempty(nd), continue; end
    T_n = size(nd, 2);

    nz = (nd - mu_neur) ./ sd_neur;
    ns = nan(size(nz));
    for nn = 1:size(nz, 1)
        ns(nn, :) = conv(nz(nn, :), gk, 'same');
    end

    t_start = ex - PRE_FRAMES;
    t_end   = ex + POST_FRAMES;
    if t_start < 1 || t_end > T_n, continue; end
    X_aligned(j, :, :) = ns(:, t_start:t_end)';
end

valid = ~any(any(isnan(X_aligned), 2), 3);
X_aligned = X_aligned(valid, :, :);
sel_lab   = sel_lab(valid);
fprintf('  After windowing: %d CoM, %d non-CoM\n', sum(sel_lab), sum(~sel_lab));

%% Figure 5j — Projection of population activity onto CoM coding axis
exit_idx = PRE_FRAMES + 1;
mu_c     = squeeze(mean(X_aligned(sel_lab,  exit_idx, :), 1));
mu_nc    = squeeze(mean(X_aligned(~sel_lab, exit_idx, :), 1));
ax_com   = mu_c - mu_nc;
ax_com   = ax_com / norm(ax_com);

proj = nan(size(X_aligned, 1), WIN_LEN);
for j = 1:size(X_aligned, 1)
    proj(j, :) = squeeze(X_aligned(j, :, :)) * ax_com;
end

t_axis = (-PRE_FRAMES:POST_FRAMES) / FPS;
m_c    = mean(proj(sel_lab,  :), 1);
s_c    = std(proj(sel_lab,  :), 0, 1) / sqrt(sum(sel_lab));
m_nc   = mean(proj(~sel_lab, :), 1);
s_nc   = std(proj(~sel_lab, :), 0, 1) / sqrt(sum(~sel_lab));

col_com   = [1.0 0.55 0.0];
col_ncom  = [0.0 0.6  0.2];

figure('Color','w','Position',[100 100 700 500]); hold on;
fill([t_axis, fliplr(t_axis)], [m_c+s_c, fliplr(m_c-s_c)], col_com, ...
    'FaceAlpha', 0.25, 'EdgeColor', 'none');
h1 = plot(t_axis, m_c, '-', 'Color', col_com, 'LineWidth', 2.5);
fill([t_axis, fliplr(t_axis)], [m_nc+s_nc, fliplr(m_nc-s_nc)], col_ncom, ...
    'FaceAlpha', 0.25, 'EdgeColor', 'none');
h2 = plot(t_axis, m_nc, '-', 'Color', col_ncom, 'LineWidth', 2.5);
xline(0, '--k', 'LineWidth', 1.2);
xlabel('Time from exit (s)'); ylabel('Projection on CoM axis');
title('Population projection on CoM axis');
legend([h1 h2], {'CoM', 'Non-CoM'}, 'Location', 'best');
box off;

%% Figure 5k — Cross-validated AUC over time (k-fold across trials)
K_FOLDS = 5;
cv = cvpartition(sel_lab, 'KFold', K_FOLDS);
auc_t = nan(K_FOLDS, WIN_LEN);
for f = 1:K_FOLDS
    tr_mask = training(cv, f);
    te_mask = test(cv, f);

    mc  = squeeze(mean(X_aligned(tr_mask &  sel_lab, exit_idx, :), 1));
    mnc = squeeze(mean(X_aligned(tr_mask & ~sel_lab, exit_idx, :), 1));
    ax  = mc - mnc;
    if norm(ax) == 0, continue; end
    ax  = ax / norm(ax);

    te_idx = find(te_mask);
    pj = nan(numel(te_idx), WIN_LEN);
    for j = 1:numel(te_idx)
        pj(j, :) = squeeze(X_aligned(te_idx(j), :, :)) * ax;
    end
    te_lab = sel_lab(te_mask);
    for tt = 1:WIN_LEN
        if numel(unique(te_lab)) < 2, continue; end
        [~, ~, ~, auc_t(f, tt)] = perfcurve(te_lab, pj(:, tt), true);
    end
end

mu_auc = mean(auc_t, 1, 'omitnan');
se_auc = std(auc_t, 0, 1, 'omitnan') / sqrt(K_FOLDS);

% Light Gaussian smoothing of the AUC trace + SEM band
AUC_SMOOTH_WIN = 9;
mu_auc = smoothdata(mu_auc, 'gaussian', AUC_SMOOTH_WIN);
se_auc = smoothdata(se_auc, 'gaussian', AUC_SMOOTH_WIN);

[peak_auc, peak_t] = max(mu_auc);
fprintf('peak AUC = %.3f at t = %.2f s from exit\n', ...
    peak_auc, t_axis(peak_t));

col_auc = [1.0 0.55 0.0];

figure('Color','w','Position',[100 100 700 500]); hold on;
fill([t_axis, fliplr(t_axis)], [mu_auc+se_auc, fliplr(mu_auc-se_auc)], ...
    col_auc, 'FaceAlpha', 0.25, 'EdgeColor', 'none');
plot(t_axis, mu_auc, '-', 'Color', col_auc, 'LineWidth', 2.5);
yline(0.5, '--k', 'LineWidth', 1.2);
xline(0,   '--k', 'LineWidth', 1.2);
xlabel('Time from exit (s)'); ylabel('Cross-validated AUC');
title(sprintf('AUC over time (peak %.2f)', peak_auc));
ylim([0.3 1]); box off;

