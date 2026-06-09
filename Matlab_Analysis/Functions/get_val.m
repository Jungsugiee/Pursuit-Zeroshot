function [v1, v2, v_diff] = get_val(trial, T)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% input
% ------
%       trial: the current trial the loop is going through
%       T: length of the trial length of time_res
%
% output
% ------
%       v1: value of prey 1
%       v2: value of prey 2
%       v_diff: value difference of prey 1 and prey 2
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    val1 = trial.valNPCs(1);
    val2 = trial.valNPCs(2);
    v1 = repmat(val1, T, 1);
    v2 = repmat(val2, T, 1);
    v_diff = repmat(val1 - val2, T, 1);
end
