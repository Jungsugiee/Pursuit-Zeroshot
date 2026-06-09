function [acc_P1toP2, acc_P2toP1] = run_cross_decoder( ...
        X_P1, Y_P1, X_P2, Y_P2, num_bins, min_samples_per_bin)
    acc_P1toP2 = nan(1, num_bins);
    acc_P2toP1 = nan(1, num_bins);
    if isempty(Y_P1) || isempty(Y_P2); return; end
    if numel(unique(Y_P1)) < 2 || numel(unique(Y_P2)) < 2; return; end

    try
        mdl = fitcnb(X_P1, Y_P1, 'DistributionNames', 'normal', 'Prior', 'uniform');
        preds = predict(mdl, X_P2);
        for b = 1:num_bins
            idx = find(Y_P2 == b);
            if numel(idx) >= min_samples_per_bin
                acc_P1toP2(b) = mean(preds(idx) == b);
            end
        end
    catch ME, fprintf('  P1->P2 err: %s\n', ME.message); end

    try
        mdl = fitcnb(X_P2, Y_P2, 'DistributionNames', 'normal', 'Prior', 'uniform');
        preds = predict(mdl, X_P1);
        for b = 1:num_bins
            idx = find(Y_P1 == b);
            if numel(idx) >= min_samples_per_bin
                acc_P2toP1(b) = mean(preds(idx) == b);
            end
        end
    catch ME, fprintf('  P2->P1 err: %s\n', ME.message); end
end
