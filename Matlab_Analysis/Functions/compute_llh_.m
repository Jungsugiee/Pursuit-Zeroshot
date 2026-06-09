function log_llh = compute_llh_(A, n, param)
% Log-likelihood improvement over mean-rate model (bits/spike)
    r = exp(A * param);
    n = reshape(n, [], 1);
    meanFR = nanmean(n);
    log_llh_model = nansum(r - n.*log(r) + log(factorial(n))) / sum(n);
    log_llh_mean  = nansum(meanFR - n.*log(meanFR) + log(factorial(n))) / sum(n);
    log_llh = (-log_llh_model + log_llh_mean) / log(2);
end
