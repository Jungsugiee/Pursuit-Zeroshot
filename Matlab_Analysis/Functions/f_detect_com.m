function [updated_data, idx_com, model] = f_detect_com(feature_data, trial_labels, idx_2prey)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% input
% ------
%       feature_data: feature data from process_neural_pipeline
%       trial_label: label of the trial results
%       idx_2prey: index of 2 prey condition trials
%
% output
% ------
%       updated_data: feature data + the LDA results (in column 66)
%       idx_com: index of trials for each session that has change of mind
%       model: PCA / LDA / LogReg Params are stored
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

    N_train = 60;
    pca_comps = 20;
    lda_comps = 10;
    conf_thresh = 0.85;
    min_duration_frames = 30;

    all_2prey_indices = idx_2prey;
    
    % For training: we need trials with labels 1 or 2 (successful catches)
    training_candidates = idx_2prey(trial_labels(idx_2prey) > 0);
    
    fprintf('Found %d total 2-prey trials\n', length(all_2prey_indices));
    fprintf('Building training set from %d valid 2-prey trials (with labels)...\n', length(training_candidates));
    
    % Check if we have any training data
    if isempty(training_candidates)
        warning('No valid 2-prey training trials found. Returning original data.');
        updated_data = feature_data;
        idx_com = [];
        model = struct();
        return;
    end

    train_X = [];
    train_Y = [];
    
    for i = training_candidates'
        trial_data = feature_data{i};
        kinematics = trial_data(:, 1:50);
        
        valid_rows = ~any(isnan(kinematics), 2);
        kinematics = kinematics(valid_rows, :);
        
        if size(kinematics, 1) > N_train
            data_end = kinematics(end-N_train+1:end, :);
            train_X = [train_X; data_end];
            train_Y = [train_Y; repmat(trial_labels(i) - 1, size(data_end, 1), 1)];
        end
    end

    if isempty(train_X)
        warning('No training data collected (trials may be too short). Returning original data.');
        updated_data = feature_data;
        idx_com = [];
        model = struct();
        return;
    end
    
    mu_X = mean(train_X);
    sigma_X = std(train_X);
    sigma_X(sigma_X == 0) = 1; 
    train_X_norm = (train_X - mu_X) ./ sigma_X;
    
    % A. PCA — retain 20 components
    [coeff_pca, score_pca, ~, ~, ~, mu_pca] = pca(train_X_norm, 'NumComponents', pca_comps);

    % B. LDA on top 10 PC scores
    lda_mdl = fitcdiscr(score_pca(:, 1:lda_comps), train_Y, 'DiscrimType', 'linear');
    W_lda = lda_mdl.Coeffs(1,2).Linear;
    C_lda = lda_mdl.Coeffs(1,2).Const;

    lda_proj_train = score_pca(:, 1:lda_comps) * W_lda + C_lda;
    
    % C. Logistic Regression
    logreg_mdl = fitglm(lda_proj_train, train_Y, 'Distribution', 'binomial');
    
    % Save model
    model.mu_X = mu_X; model.sigma_X = sigma_X;
    model.coeff_pca = coeff_pca; model.mu_pca = mu_pca;
    model.W_lda = W_lda; model.C_lda = C_lda;
    model.logreg = logreg_mdl;

    updated_data = feature_data;
    idx_com = [];
   
    
    for i = all_2prey_indices'
        raw_trial = feature_data{i}(:, 1:50);
        T = size(raw_trial, 1);
        lda_output = nan(T, 1);
        prob_output = nan(T, 1);
        nan_mask = any(isnan(raw_trial), 2);
        valid_idx = find(~nan_mask);
        
        if ~isempty(valid_idx)
            X_clean = raw_trial(valid_idx, :);

            X_norm = (X_clean - mu_X) ./ sigma_X;
            X_pca  = (X_norm - mu_pca) * coeff_pca;
            X_lda  = X_pca(:, 1:lda_comps) * W_lda + C_lda;
            p_curve = predict(logreg_mdl, X_lda);
            
            lda_output(valid_idx) = X_lda;
            prob_output(valid_idx) = p_curve;
            
            last_valid_idx = valid_idx(end);
            if last_valid_idx < T
                lda_output(last_valid_idx+1:end) = lda_output(last_valid_idx);
                prob_output(last_valid_idx+1:end) = prob_output(last_valid_idx);
            end
        end
        
        updated_data{i}(:, 66) = lda_output; 

        if trial_labels(i) == 0, continue; end
        
        final_choice = trial_labels(i); 
        is_CoM = false;
        
        is_conf_P1 = prob_output < (1 - conf_thresh);
        is_conf_P2 = prob_output > conf_thresh;
        
        if final_choice == 2 
            [max_run_P1, run_end_idx] = get_max_consecutive(is_conf_P1);
            if max_run_P1 >= min_duration_frames
                idx_P2_start = find(is_conf_P2, 1, 'first');
                if isempty(idx_P2_start); idx_P2_start = T; end
                
                if run_end_idx < idx_P2_start
                    is_CoM = true;
                end
            end
            
        elseif final_choice == 1
            [max_run_P2, run_end_idx] = get_max_consecutive(is_conf_P2);
            if max_run_P2 >= min_duration_frames
                idx_P1_start = find(is_conf_P1, 1, 'first');
                if isempty(idx_P1_start); idx_P1_start = T; end
                
                if run_end_idx < idx_P1_start
                    is_CoM = true;
                end
            end
        end
        
        if is_CoM
            idx_com = [idx_com; i]; 
        end
    end
end

function [max_len, end_idx] = get_max_consecutive(logical_vec)
    % Helper: Finds the longest consecutive run of 1s (ignores NaNs/0s)
    if ~any(logical_vec)
        max_len = 0; end_idx = 0; return;
    end
    
    logical_vec(isnan(logical_vec)) = 0;
    
    diffs = diff([0; logical_vec(:); 0]);
    starts = find(diffs == 1);
    ends = find(diffs == -1) - 1;
    
    run_lengths = ends - starts + 1;
    [max_len, max_loc] = max(run_lengths);
    end_idx = ends(max_loc);
end