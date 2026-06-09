function rew = get_reward(trial, T)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% input
% ------
%       trial: the trial the loop is currenly going through
%       T: vector of length of frames, length of time_res
%
% output
% ------
%       rew: reward of the trial the monkey received
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    r = trial.reward;
    rew = repmat(r, T, 1);
end
