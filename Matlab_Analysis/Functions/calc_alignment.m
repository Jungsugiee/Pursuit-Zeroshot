function val = calc_alignment(data1, data2, k)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% input
% ------
%       data1:  (T*C) x N matrix, reference dataset whose top-k PCs
%               define the subspace (e.g., P1)
%       data2:  (T*C) x N matrix, projected dataset whose variance is
%               measured within the data1 subspace (e.g., P2)
%       k:      number of PCs to use for the subspace
%
% output
% ------
%       val:    alignment index in [0, 1]. Fraction of data2's top-k
%               variance captured by data1's top-k PC subspace.
%               1 = perfectly aligned, 0 = orthogonal.
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    [coeff1, ~, ~] = pca(data1);         % PCs of reference dataset
    [~, ~, latent2] = pca(data2);        % Eigenvalues of projected dataset
    cov2 = cov(data2);                   % Covariance of projected dataset
    D1 = coeff1(:, 1:k);                 % Top-k PCs of reference
    sig2 = sum(latent2(1:k));            % Total variance in top-k PCs of data2
    val = trace(D1' * cov2 * D1) / sig2; % Alignment index
end
