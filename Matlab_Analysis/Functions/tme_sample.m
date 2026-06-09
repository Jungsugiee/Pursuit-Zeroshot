function S_flat = tme_sample(model)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% input
% ------
%       model:  struct from tme_fit containing Q_T, Q_N, Q_C (mode
%               eigenvectors), S_eig_inv (scaling tensor), M (mean
%               structure), and dimension fields T, N, C, n_t, n_c, n_n
%
% output
% ------
%       S_flat: (n_t * n_c) x n_n matrix, one surrogate dataset that
%               preserves the marginal covariance structure of the
%               original data while being otherwise random
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % Generate standard normal white noise
    Z = randn(model.T, model.N, model.C);

    % Scale by inverse-sqrt of lambda sums (sets correct variances)
    Z_scaled = Z .* model.S_eig_inv;

    % Rotate along time mode
    S_tmp = reshape(model.Q_T * reshape(Z_scaled, model.T, []), [model.T, model.N, model.C]);

    % Rotate along neuron mode
    S_tmp = permute(S_tmp, [2, 1, 3]);
    S_tmp = reshape(model.Q_N * reshape(S_tmp, model.N, []), [model.N, model.T, model.C]);
    S_tmp = permute(S_tmp, [2, 1, 3]);

    % Rotate along condition mode
    S_tmp = permute(S_tmp, [3, 1, 2]);
    S_tmp = reshape(model.Q_C * reshape(S_tmp, model.C, []), [model.C, model.T, model.N]);
    S_tmp = permute(S_tmp, [2, 3, 1]); % Back to T x N x C

    % Add mean structure back
    S_tensor = S_tmp + model.M;

    % Flatten to (T*C) x N output format
    S_tensor_out = permute(S_tensor, [1, 3, 2]);
    S_flat = reshape(S_tensor_out, [model.n_t * model.n_c, model.n_n]);
end
