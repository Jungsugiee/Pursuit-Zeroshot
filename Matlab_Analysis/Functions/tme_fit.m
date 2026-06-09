function model = tme_fit(X_flat, n_t, n_c, n_n)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% input
% ------
%       X_flat: (n_t * n_c) x n_n matrix, flattened neural data
%       n_t:    number of time bins
%       n_c:    number of conditions
%       n_n:    number of neurons (or PCs)
%
% output
% ------
%       model:  struct containing TME model parameters for surrogate
%               generation via tme_sample. Fields:
%                 Q_T, Q_N, Q_C  - eigenvectors per tensor mode
%                 S_eig_inv      - T x N x C scaling tensor
%                 M              - T x N x C additive mean structure
%                 T, N, C        - dimensions after permutation
%                 n_t, n_c, n_n  - original input dimensions
%
% Fits a Tensor Maximum Entropy (TME) model from Elsayed (2017) 
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % 1. Reshape and Center
    X_orig = reshape(X_flat, [n_t, n_c, n_n]);
    X = permute(X_orig, [1, 3, 2]); % Time x Neurons x Conditions
    [T, N, C] = size(X);

    % Compute marginal means per mode
    mu_T = mean(X, [2, 3]);
    mu_N = mean(X, [1, 3]);
    mu_C = mean(X, [1, 2]);
    grand_mu = mean(X(:));

    % Additive mean structure: sum of marginal means minus grand mean
    M = zeros(T, N, C);
    for t=1:T, for n=1:N, for c=1:C
        M(t,n,c) = mu_T(t) + mu_N(n) + mu_C(c) - 2*grand_mu;
    end; end; end
    X_cent = X - M;

    % 2. Eigen-decomposition per mode (time, neuron, condition)
    X_T = reshape(X_cent, [T, N*C]);
    [Q_T, E_T_mat] = eig(X_T * X_T');
    [e_T, idx] = sort(diag(E_T_mat), 'descend'); Q_T = Q_T(:, idx);
    e_T(e_T <= 0) = 1e-9;

    X_N = reshape(permute(X_cent, [2, 1, 3]), [N, T*C]);
    [Q_N, E_N_mat] = eig(X_N * X_N');
    [e_N, idx] = sort(diag(E_N_mat), 'descend'); Q_N = Q_N(:, idx);
    e_N(e_N <= 0) = 1e-9;

    X_C = reshape(permute(X_cent, [3, 1, 2]), [C, T*N]);
    [Q_C, E_C_mat] = eig(X_C * X_C');
    [e_C, idx] = sort(diag(E_C_mat), 'descend'); Q_C = Q_C(:, idx);
    e_C(e_C <= 0) = 1e-9;

    % 3. Solve for lambda parameters via score equations (fsolve)
    x0 = [1./(3*e_T); 1./(3*e_N); 1./(3*e_C)];
    options = optimoptions('fsolve', 'Display', 'off', 'MaxFunctionEvaluations', 20000);
    obj_fun = @(x) tme_score_eq(x, e_T, e_N, e_C, T, N, C);
    [x_sol, ~] = fsolve(obj_fun, x0, options);

    % 4. Pre-compute scaling tensor from solved lambdas
    lam_T = x_sol(1:T);
    lam_N = x_sol(T+1 : T+N);
    lam_C = x_sol(T+N+1 : end);
    S_eig_inv = zeros(T, N, C);
    for t=1:T, for n=1:N, for c=1:C
        val = lam_T(t) + lam_N(n) + lam_C(c);
        if val <= 0; val = 1e-9; end
        S_eig_inv(t,n,c) = 1.0 / sqrt(val);
    end; end; end

    % Store Model
    model.Q_T = Q_T;
    model.Q_N = Q_N;
    model.Q_C = Q_C;
    model.S_eig_inv = S_eig_inv;
    model.M = M;
    model.T = T; model.N = N; model.C = C;
    model.n_t = n_t; model.n_c = n_c; model.n_n = n_n;
end
