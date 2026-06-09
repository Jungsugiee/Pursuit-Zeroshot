%% Example: Spline GLM Analysis for a Single Session
%
% This script demonstrates the spline-based GLM (Generalized Linear Model)
% analysis pipeline on a single session (session 32). It fits Poisson GLMs
% with spline basis functions for three task variables — goal angle (G),
% distance (D), and affordance (A) — and uses forward feature selection
% with k-fold cross-validation to identify the best encoding model.
%
% An example neuron (Cell 1) is plotted showing empirical vs. model-
% predicted tuning curves for each variable.
%
% Required data:
%   data/sample_cell.mat containing:
%     - all_var:    [T x 3] matrix with columns [angle, distance, affordance]
%     - spiketrain: [T x N] spike count matrix (N neurons)

clear; clc; close all;

%% 1. Configuration
base_path = fileparts(mfilename('fullpath'));
session_file = fullfile(base_path, 'data', 'sample_cell.mat');

% Parameters
min_spike_threshold = 500;  % minimum spike count to include a neuron
dt = 0.05;                  % time bin size (s)
tension = 0.5;              % Catmull-Rom spline tension
numFolds = 5;               % number of cross-validation folds
numPts = 3 * round(1/dt);   % points per segment for CV partitioning

% Spline knot counts
n_knots_ang = 12;  % circular spline for angle
n_knots_lin = 8;   % linear spline for distance and affordance

% Empirical tuning curve parameters
num_emp_bins = 50;
smooth_window = 5;
smooth_method = 'gaussian';

% Model definitions: 1=G, 2=D, 3=A, 4=GD, 5=GA, 6=DA, 7=GDA
model_combos = {[1], [2], [3], [1,2], [1,3], [2,3], [1,2,3]};
combo_names = {'G', 'D', 'A', 'GD', 'GA', 'DA', 'GDA'};

% Target neuron to plot
target_neuron = 1;

%% 2. Load Data
fprintf('Loading %s...\n', session_file);
data = load(session_file);
all_var = data.all_var;       % [T x 3]: angle, distance, affordance
spiketrain = data.spiketrain; % [T x N]

% Filter neurons by spike count
spike_counts = sum(spiketrain, 1);
good_neurons = spike_counts >= min_spike_threshold;
spiketrain = spiketrain(:, good_neurons);
n_neurons = size(spiketrain, 2);
T_len = size(all_var, 1);

fprintf('Neurons passing threshold: %d\n', n_neurons);

%% 3. Generate Spline Basis Matrices
[train_ind, test_ind] = compute_test_train_ind_(numFolds, numPts, T_len);

% Angle (circular, 0 to 2*pi)
ang_data = mod(all_var(:,1), 2*pi);
ang_vec = linspace(0, 2*pi, n_knots_ang+1);
ang_vec = ang_vec(1:end-1);
A{1} = spline_1d_circ_(ang_data, ang_vec, tension);

% Distance (linear)
dis_vec = linspace(min(all_var(:,2))-0.1, max(all_var(:,2)), n_knots_lin);
A{2} = spline_1d_(all_var(:,2), dis_vec, tension);

% Affordance (linear)
aff_vec = linspace(min(all_var(:,3))-0.1, max(all_var(:,3)), n_knots_lin);
A{3} = spline_1d_(all_var(:,3), aff_vec, tension);

%% 4. Fit All 7 Models (Target Neuron)
n = target_neuron;
spikes = spiketrain(:, n);
fprintf('Fitting 7 models for Cell %d...\n', n);

llh_per_fold = zeros(7, numFolds);
models = cell(7, 1);

for m = 1:7
    var_idx = model_combos{m};

    % Build design matrix: intercept + spline bases
    X = ones(T_len, 1);
    for v = 1:length(var_idx)
        X = [X, A{var_idx(v)}]; %#ok<AGROW>
    end

    [testFit, ~, param] = fit_model_kfold_(X, spikes, test_ind, train_ind);

    models{m}.param = param;
    models{m}.test_llh = mean(testFit);
    llh_per_fold(m, :) = testFit;

    fprintf('  Model %s: test LLH = %.4f bits/spike\n', combo_names{m}, mean(testFit));
end

%% 5. Forward Feature Selection
best_idx = 0;
current_p = 1.0;

% Step A: best single variable vs null (zero)
single_means = mean(llh_per_fold(1:3, :), 2);
[max_single_llh, best_single_loc] = max(single_means);
[h_single, p_single] = ttest(llh_per_fold(best_single_loc, :), 0, ...
    'Tail', 'right', 'Alpha', 0.05);

if h_single && max_single_llh > 0
    best_idx = best_single_loc;
    current_p = p_single;

    % Step B: best double containing best single vs best single
    candidate_doubles = find(cellfun(@(x) ismember(best_single_loc, x) && length(x)==2, model_combos));
    double_means = mean(llh_per_fold(candidate_doubles, :), 2);
    [~, best_double_rel] = max(double_means);
    best_double_idx = candidate_doubles(best_double_rel);

    [h_double, p_double] = ttest(llh_per_fold(best_double_idx, :), ...
        llh_per_fold(best_idx, :), 'Tail', 'right', 'Alpha', 0.05);

    if h_double
        best_idx = best_double_idx;
        current_p = p_double;

        % Step C: triple vs best double
        [h_triple, p_triple] = ttest(llh_per_fold(7, :), ...
            llh_per_fold(best_idx, :), 'Tail', 'right', 'Alpha', 0.05);

        if h_triple
            best_idx = 7;
            current_p = p_triple;
        end
    end
end

if best_idx > 0
    fprintf('\nBest model: %s (p = %.4f)\n', combo_names{best_idx}, current_p);
else
    fprintf('\nNo significant model found.\n');
end

%% 6. Plot Example Cell Tuning Curves
best_model = best_idx;
var_idx = model_combos{best_model};
param = models{best_model}.param(:);

% Reconstruct predicted spike rate
X = ones(T_len, 1);
for v = 1:length(var_idx)
    X = [X, A{var_idx(v)}]; %#ok<AGROW>
end
pred_spikes = exp(X * param);

% Compute smoothed tuning curves (empirical vs model)
[y_emp_ang, x_ang] = get_matched_smoothing_(ang_data, spikes, 0, 2*pi, dt, true, n_knots_ang);
[y_mod_ang, ~]     = get_matched_smoothing_(ang_data, pred_spikes, 0, 2*pi, dt, true, n_knots_ang);

d_min = min(all_var(:,2)); d_max = max(all_var(:,2));
[y_emp_dis, x_dis] = get_matched_smoothing_(all_var(:,2), spikes, d_min, d_max, dt, false, n_knots_lin);
[y_mod_dis, ~]     = get_matched_smoothing_(all_var(:,2), pred_spikes, d_min, d_max, dt, false, n_knots_lin);

a_min = min(all_var(:,3)); a_max = max(all_var(:,3));
[y_emp_aff, x_aff] = get_matched_smoothing_(all_var(:,3), spikes, a_min, a_max, dt, false, n_knots_lin);
[y_mod_aff, ~]     = get_matched_smoothing_(all_var(:,3), pred_spikes, a_min, a_max, dt, false, n_knots_lin);

% --- Plot ---
has_G = ismember(1, var_idx);
has_D = ismember(2, var_idx);
has_A = ismember(3, var_idx);

fig = figure('Position', [100, 100, 1400, 400], 'Color', 'w');

subplot(1,3,1);
plot(x_ang, y_emp_ang, 'k-', 'LineWidth', 2); hold on;
if has_G, plot(x_ang, y_mod_ang, 'r-', 'LineWidth', 2);
else,     plot(x_ang, y_mod_ang, 'r--', 'LineWidth', 1.5); end
xlabel('Goal Angle (rad)'); ylabel('Firing Rate (spk/s)');
axis tight; box off; ylim([0.5 1.2]);

subplot(1,3,2);
plot(x_dis, y_emp_dis, 'k-', 'LineWidth', 2); hold on;
if has_D, plot(x_dis, y_mod_dis, 'r-', 'LineWidth', 2);
else,     plot(x_dis, y_mod_dis, 'r--', 'LineWidth', 1.5); end
xlabel('Distance'); ylabel('Firing Rate (spk/s)');
axis tight; box off; ylim([0.5 1.2]);

subplot(1,3,3);
plot(x_aff, y_emp_aff, 'k-', 'LineWidth', 2); hold on;
if has_A, plot(x_aff, y_mod_aff, 'r-', 'LineWidth', 2);
else,     plot(x_aff, y_mod_aff, 'r--', 'LineWidth', 1.5); end
xlabel('Affordance'); ylabel('Firing Rate (spk/s)');
axis tight; box off; ylim([0.5 1.2]);

sgtitle(sprintf('Cell %d — Best Model: %s (p = %.3g)', n, combo_names{best_model}, current_p));

% Save
save_dir = fullfile(base_path, 'data', 'smooth_tuning_plots');
if ~exist(save_dir, 'dir'), mkdir(save_dir); end
saveas(fig, fullfile(save_dir, sprintf('Example_Cell_%03d_session32_%s.png', n, combo_names{best_model})));
fprintf('Plot saved.\n');

%% ========================================================================
%  HELPER FUNCTIONS
%  ========================================================================

function [X, cpts_all] = spline_1d_(y, cpts, s)
% Linear 1D spline basis (Catmull-Rom)
    S = [-s 2-s s-2 s; 2*s s-3 3-2*s -s; -s 0 s 0; 0 1 0 0];
    bin1 = cpts(2) - cpts(1);
    bin2 = cpts(end) - cpts(end-1);
    cpts_all = [cpts(1)-bin1 cpts cpts(end)+bin2];
    X = zeros(length(y), length(cpts_all));
    num_c_pts = length(cpts_all);
    for i = 1:length(y)
        nearest_c_pt_index = max(find(cpts_all < y(i))); %#ok<MXFND>
        nearest_c_pt_time = cpts_all(nearest_c_pt_index);
        next_c_pt_time = cpts_all(nearest_c_pt_index+1);
        u = (y(i) - nearest_c_pt_time) / (next_c_pt_time - nearest_c_pt_time);
        p = [u^3 u^2 u 1] * S;
        X(i,:) = [zeros(1, nearest_c_pt_index-2) p zeros(1, num_c_pts-4-(nearest_c_pt_index-2))];
    end
end

function X = spline_1d_circ_(y, cpts, s)
% Circular 1D spline basis (wraps 0 to 2*pi)
    S = [-s 2-s s-2 s; 2*s s-3 3-2*s -s; -s 0 s 0; 0 1 0 0];
    X = zeros(length(y), length(cpts));
    for i = 1:length(y)
        if y(i) > 0
            nearest_c_pt_index = max(find(cpts < y(i))); %#ok<MXFND>
            nearest_c_pt_time = cpts(nearest_c_pt_index);
        else
            nearest_c_pt_index = numel(cpts);
            nearest_c_pt_time = cpts(nearest_c_pt_index);
        end
        if y(i) > cpts(end) || y(i) == 0
            next_c_pt_time = cpts(1);
        else
            next_c_pt_time = cpts(nearest_c_pt_index+1);
        end
        u = mod(y(i) - nearest_c_pt_time, pi) / mod(next_c_pt_time - nearest_c_pt_time, pi);
        p = [u^3 u^2 u 1] * S;
        temp_x = [p zeros(1, numel(cpts)-4)];
        X(i,:) = circshift(temp_x, [0, nearest_c_pt_index-2]);
    end
end

function [f, df, hessian] = glm_model_(param, data)
% Poisson GLM objective with L2 regularization
    X = data{1};
    Y = reshape(data{2}, [], 1);
    u = X * param;
    rate = exp(u);
    alpha = 1;  % L2 weight
    f = sum(rate - Y.*u) + 0.5*alpha*sum(param.^2);
    df = real(X' * (rate - Y) + alpha*param);
    hessian = bsxfun(@times, rate, X)' * X + alpha*eye(numel(param));
end

function log_llh = compute_llh_(A, n, param)
% Log-likelihood improvement over mean-rate model (bits/spike)
    r = exp(A * param);
    n = reshape(n, [], 1);
    meanFR = nanmean(n);
    log_llh_model = nansum(r - n.*log(r) + log(factorial(n))) / sum(n);
    log_llh_mean  = nansum(meanFR - n.*log(meanFR) + log(factorial(n))) / sum(n);
    log_llh = (-log_llh_model + log_llh_mean) / log(2);
end

function [testFit, trainFit, param_mean] = fit_model_kfold_(A, spiketrain, test_ind, train_ind)
% K-fold cross-validated GLM fitting
    numFolds = length(test_ind);
    numCol = size(A, 2);
    testFit = nan(numFolds, 1);
    trainFit = nan(numFolds, 1);
    paramMat = nan(numFolds, numCol);
    param = [];

    for k = 1:numFolds
        fprintf('\t\tFold %d/%d\n', k, numFolds);
        test_spikes = spiketrain(test_ind{k});
        test_A = A(test_ind{k}, :);
        train_spikes = spiketrain(train_ind{k});
        train_A = A(train_ind{k}, :);

        options = optimoptions('fminunc', 'Algorithm', 'trust-region', ...
            'SpecifyObjectiveGradient', true, 'HessianFcn', 'objective', 'Display', 'off');

        dat = {train_A, train_spikes};
        if k == 1
            init_param = 1e-3 * randn(numCol, 1);
        else
            init_param = param;
        end
        param = fminunc(@(p) glm_model_(p, dat), init_param, options);

        paramMat(k,:) = param;
        testFit(k)  = compute_llh_(test_A, test_spikes, param);
        trainFit(k) = compute_llh_(train_A, train_spikes, param);
    end
    param_mean = nanmean(paramMat);
end

function [train_ind, test_ind] = compute_test_train_ind_(numFolds, numPts, T)
% Partition data into k-fold cross-validation indices
    numSeg = ceil(T / (numFolds * numPts));
    oneSeg = ones(numPts, 1) * (1:numFolds);
    new_ind = repmat(oneSeg(:), numSeg, 1);
    new_ind = new_ind(1:T);
    test_ind = cell(numFolds, 1);
    train_ind = cell(numFolds, 1);
    for k = 1:numFolds
        test_ind{k} = find(new_ind == k);
        train_ind{k} = setdiff(1:T, test_ind{k});
    end
end

function [smooth_rate, grid_x] = get_matched_smoothing_(var_data, spike_data, min_v, max_v, dt, is_circular, num_knots)
% Gaussian kernel-smoothed tuning curve
    num_pts = 100;
    grid_x = linspace(min_v, max_v, num_pts)';
    smooth_rate = zeros(num_pts, 1);
    range = max_v - min_v;
    sigma = range / num_knots;
    for i = 1:num_pts
        d = abs(var_data - grid_x(i));
        if is_circular
            d = min(d, range - d);
        end
        weights = exp(-0.5 * (d / sigma).^2);
        if sum(weights) < 1e-6
            smooth_rate(i) = 0;
        else
            smooth_rate(i) = sum(weights .* spike_data) / (sum(weights) * dt);
        end
    end
end
