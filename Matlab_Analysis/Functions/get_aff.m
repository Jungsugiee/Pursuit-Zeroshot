function aff = get_aff(dist, s_self, s_prey, val, fps)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% input
% ------
%       dist:   Distance between self and prey (vector)
%       s_self: Speed of self (vector)
%       s_prey: Speed of prey (vector)
%       val:    Value of prey (scalar, e.g., 1.0)
%       fps:    Frames per second (e.g., 20 for binned data)
%
% output
% ------
%       aff:    Affordance value (0 to val)
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    
    % --- Parameters (Matching your script) ---
    lambda = 0.4;
    max_seconds = 20; 
    max_time_frames = max_seconds * fps; % e.g., 400 frames at 20Hz
    
    T = length(dist);
    
    % --- 1. Calculate Closing Speed ---
    v_close = s_self - s_prey;
    
    % --- 2. Calculate Time-to-Contact (Frames) ---
    % Initialize with max time (very low affordance)
    ttc_frames = max_time_frames * ones(T, 1);
    
    % Only calculate for "closing in" (positive closing speed)
    % Using 1e-4 tolerance to avoid division by zero
    valid_mask = v_close > 1e-4;
    
    if any(valid_mask)
        ttc_frames(valid_mask) = dist(valid_mask) ./ v_close(valid_mask);
    end
    
    % Cap at max time
    ttc_frames(ttc_frames > max_time_frames) = max_time_frames;
    
    % --- 3. Calculate Affordance ---
    % Convert frames to seconds for the exponent: t_sec = frames / fps
    ttc_sec = ttc_frames / fps;
    
    aff = val * exp(-lambda * ttc_sec);

end