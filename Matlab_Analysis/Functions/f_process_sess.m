function [feature_data, trial_labels, idx_1prey, idx_2prey] = f_process_sess(vars)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% input
% ------
%       vars: variables data loaded from the original dataset
%
% output
% ------
%       feature_data: a cell array of (T x 8) for prey 1 trials and 
%                     (T x 66) for 2 prey trials.
%       trial_label: label data for training of the LDA model
%       idx_1prey / idx_2prey: index for each session of the conditions
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

    n_trial = length(vars);
    feature_data = cell(n_trial, 1);
    trial_labels = zeros(n_trial, 1);
    
    idx_1prey   = [];
    idx_2prey   = [];

    for idx = 1:n_trial

        if isfield(vars{idx}, 'time_res')
            len = length(vars{idx}.time_res);
        else
            len = size(vars{idx}.self_pos{1}, 1); 
        end
        
        if len < 60, continue; end
    
        num_prey = size(vars{idx}.prey_pos, 2);
    
        if num_prey == 1
            idx_1prey(end+1) = idx; 
        elseif num_prey == 2
            idx_2prey(end+1) = idx; 
        end
    end
    
    idx_1prey = idx_1prey';
    idx_2prey = idx_2prey';

    valid_trials = sort([idx_1prey; idx_2prey]);
    
    for i = 1:length(valid_trials)
        tr = valid_trials(i);
        
        try
            self_xy  = vars{tr}.self_pos{1,1};
            prey1_xy = vars{tr}.prey_pos{1,1};
            
            if size(self_xy, 2) > 2; self_xy = self_xy'; end
            if size(prey1_xy, 2) > 2; prey1_xy = prey1_xy'; end
            
            T = size(self_xy, 1);
            % prey 1
            if ismember(tr, idx_1prey)
                [vel_A, ~]  = get_vel_acc(self_xy);
                [vel_P1, ~] = get_vel_acc(prey1_xy);
                spd_A  = vecnorm(vel_A, 2, 2);
                spd_P1 = vecnorm(vel_P1, 2, 2);
                
                F_small = zeros(T, 8);
                F_small(:, 1) = spd_A;
                F_small(:, 2) = spd_P1;
                F_small(:, 3) = get_angle(self_xy, vel_A, prey1_xy);
                dist_p1 = get_dist(self_xy, prey1_xy);
                F_small(:, 4) = dist_p1;
                val1 = vars{tr}.valNPCs(1);
                F_small(:, 5) = repmat(val1, T, 1);
                F_small(:, 6) = get_reward(vars{tr}, T);
                real_val = vars{tr}.valNPCs(1); % <--- CHANGE THIS to the correct field
                if real_val == 1 && vars{tr}.reward < 1 % Sanity check
                     % If valNPCs is 1 but reward is 0.5, try to find the 0.5
                     % specific_val = vars{tr}.actual_reward_magnitude; 
                end
                aff1 = get_aff(dist_p1, spd_A, spd_P1, val1, 60);
                F_small(:, 7) = aff1;
                F_small(:, 8) = [0; diff(aff1)]; % Affordance derivative
                
                feature_data{tr} = F_small;
                
                rew = vars{tr}.reward;
                if abs(rew - val1) < 1e-6 && rew > 0, trial_labels(tr) = 1; else, trial_labels(tr) = 0; end
                
            % prey 2    
            elseif ismember(tr, idx_2prey)
                prey2_xy = vars{tr}.prey_pos{1,2};
                if size(prey2_xy, 2) > 2; prey2_xy = prey2_xy'; end
                
                [vel_A, acc_A]   = get_vel_acc(self_xy);
                [vel_P1, acc_P1] = get_vel_acc(prey1_xy);
                [vel_P2, acc_P2] = get_vel_acc(prey2_xy);
                
                spd_A  = vecnorm(vel_A, 2, 2);
                spd_P1 = vecnorm(vel_P1, 2, 2);
                spd_P2 = vecnorm(vel_P2, 2, 2);
                mag_acc_A  = vecnorm(acc_A, 2, 2);
                mag_acc_P1 = vecnorm(acc_P1, 2, 2);
                mag_acc_P2 = vecnorm(acc_P2, 2, 2);
                
                F = zeros(T, 66);
                
                F(:, 1) = spd_A; F(:, 2) = spd_P1; F(:, 3) = spd_P2;
                F(:, 4) = mag_acc_A; F(:, 5) = mag_acc_P1; F(:, 6) = mag_acc_P2;
                F(:, 7) = spd_A - spd_P1; F(:, 8) = spd_A - spd_P2;
                F(:, 9) = mag_acc_A - mag_acc_P1; F(:, 10)= mag_acc_A - mag_acc_P2;
                
                lags = 1:5; col_idx = 11;
                for k = lags
                    vel_A_fut = [vel_A(1+k:end, :); nan(k, 2)];
                    pos_A_fut = [self_xy(1+k:end, :); nan(k, 2)];
                    
                    cs_P1  = get_cosim(vel_A_fut, vel_P1);
                    dst_P1 = vecnorm(pos_A_fut - prey1_xy, 2, 2);
                    cs_P2  = get_cosim(vel_A_fut, vel_P2);
                    dst_P2 = vecnorm(pos_A_fut - prey2_xy, 2, 2);
                    
                    F(:, col_idx)   = cs_P1; 
                    F(:, col_idx+1) = cs_P2; 
                    F(:, col_idx+2) = [0; diff(cs_P1)]; 
                    F(:, col_idx+3) = [0; diff(cs_P2)]; 
                    F(:, col_idx+4) = dst_P1; 
                    F(:, col_idx+5) = dst_P2; 
                    F(:, col_idx+6) = [0; diff(dst_P1)]; 
                    F(:, col_idx+7) = [0; diff(dst_P2)]; 
                    col_idx = col_idx + 8;
                end

                F(:, 51) = get_angle(self_xy, vel_A, prey1_xy);
                F(:, 52) = get_angle(self_xy, vel_A, prey2_xy);
                dist_p1 = get_dist(self_xy, prey1_xy);
                dist_p2 = get_dist(self_xy, prey2_xy);
                F(:, 53) = dist_p1;
                F(:, 54) = dist_p2;
                F(:, 55) = get_dist(prey1_xy, prey2_xy);
                
                [val_p1_vec, val_p2_vec, val_diff_vec] = get_val(vars{tr}, T);
                F(:, 56) = val_p1_vec;
                F(:, 57) = val_p2_vec;
                F(:, 58) = get_reward(vars{tr}, T);
                F(:, 59) = val_diff_vec;

                real_val1 = vars{tr}.valNPCs(1); % Check if this holds the 0.5
                real_val2 = vars{tr}.valNPCs(2); 
        
                aff1 = get_aff(dist_p1, spd_A, spd_P1, real_val1, 60);
                aff2 = get_aff(dist_p2, spd_A, spd_P2, real_val2, 60);
                
                F(:, 60) = aff1; 
                F(:, 61) = aff2;
                        
                F(:, 62) = aff1 - aff2;
                
                % NEW: Affordance derivatives
                F(:, 63) = [0; diff(aff1)];  % Affordance derivative of P1
                F(:, 64) = [0; diff(aff2)];  % Affordance derivative of P2
                F(:, 65) = [0; diff(aff1 - aff2)];  % Derivative of change in affordance
                
                % Place holder for result of LDA model (moved to column 66)
                F(:, 66) = nan(T, 1);
                
                feature_data{tr} = F;
                
                rew = vars{tr}.reward;
                vals = vars{tr}.valNPCs;
                if abs(rew - vals(1)) < 1e-6 && rew > 0, trial_labels(tr) = 1;
                elseif abs(rew - vals(2)) < 1e-6 && rew > 0, trial_labels(tr) = 2;
                else, trial_labels(tr) = 0;
                end
            end

        catch ME
            warning('Error in trial %d: %s', tr, ME.message);
        end
        
    end
end