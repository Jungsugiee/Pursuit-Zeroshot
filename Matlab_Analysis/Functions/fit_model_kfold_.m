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
