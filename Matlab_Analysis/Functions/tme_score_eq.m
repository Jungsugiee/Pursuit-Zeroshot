function F = tme_score_eq(x, e_T, e_N, e_C, T, N, C)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% input
% ------
%       x:    (T+N+C) x 1 vector of lambda parameters to solve for
%       e_T:  T x 1 vector, eigenvalues of the time-mode covariance
%       e_N:  N x 1 vector, eigenvalues of the neuron-mode covariance
%       e_C:  C x 1 vector, eigenvalues of the condition-mode covariance
%       T:    number of time bins
%       N:    number of neurons
%       C:    number of conditions
%
% output
% ------
%       F:    (T+N+C) x 1 residual vector for fsolve. When F = 0, the
%             lambdas satisfy the TME score equations ensuring the
%             surrogate marginal covariances match the original data.
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    l_T = x(1:T); l_N = x(T+1 : T+N); l_C = x(T+N+1 : end);
    L_T = reshape(l_T, [T, 1, 1]);
    L_N = reshape(l_N, [1, N, 1]);
    L_C = reshape(l_C, [1, 1, C]);
    InvDenom = 1 ./ (L_T + L_N + L_C);

    F = [sum(InvDenom, [2, 3]) - e_T;
         reshape(sum(InvDenom, [1, 3]), [N, 1]) - e_N;
         reshape(sum(InvDenom, [1, 2]), [C, 1]) - e_C];
end
