function [X_P1, Y_P1, X_P2, Y_P2] = build_feature_set( ...
        psths, updated_data, idx_2prey, smooth_window, neural_lag, ...
        capture_radius, mode, edges)
    X_P1 = []; Y_P1 = [];
    X_P2 = []; Y_P2 = [];

    for k = 1:numel(idx_2prey)
        t_idx  = idx_2prey(k);
        if t_idx > numel(updated_data) || t_idx > numel(psths); continue; end
        behav  = updated_data{t_idx};
        neural = psths{t_idx};
        if isempty(behav) || isempty(neural) || size(behav,2) < 54; continue; end

        neural = smoothdata(neural, 2, 'gaussian', smooth_window);
        n_time  = min(size(behav,1), size(neural,2));
        b_trace = behav(1:n_time, :);
        n_trace = neural(:, 1:n_time);
        if neural_lag > 0
            n_trace = n_trace(:, 1:end-neural_lag);
            b_trace = b_trace(1+neural_lag:end, :);
        elseif neural_lag < 0
            lag = abs(neural_lag);
            b_trace = b_trace(1:end-lag, :);
            n_trace = n_trace(:, 1+lag:end);
        end
        n_trace = n_trace';

        switch mode
            case 'distance'
                tr_p1 = b_trace(:, 53);
                tr_p2 = b_trace(:, 54);
                target_p1 = min(behav(:,53)) < capture_radius && min(behav(:,54)) > capture_radius;
                target_p2 = min(behav(:,54)) < capture_radius && min(behav(:,53)) > capture_radius;
            case 'angle'
                tr_p1 = mod(b_trace(:, 51), 2*pi);
                tr_p2 = mod(b_trace(:, 52), 2*pi);
                target_p1 = min(behav(:,53)) < min(behav(:,54));
                target_p2 = ~target_p1;
        end

        if target_p1
            yb = discretize(tr_p1, edges);
            X_P1 = [X_P1; n_trace]; %#ok<AGROW>
            Y_P1 = [Y_P1; yb];      %#ok<AGROW>
        elseif target_p2
            yb = discretize(tr_p2, edges);
            X_P2 = [X_P2; n_trace]; %#ok<AGROW>
            Y_P2 = [Y_P2; yb];      %#ok<AGROW>
        end
    end

    v1 = ~isnan(Y_P1); X_P1 = X_P1(v1,:); Y_P1 = Y_P1(v1);
    v2 = ~isnan(Y_P2); X_P2 = X_P2(v2,:); Y_P2 = Y_P2(v2);

    rng(1);
    if ~isempty(X_P1), X_P1 = X_P1 + randn(size(X_P1)) * 1e-6; end
    if ~isempty(X_P2), X_P2 = X_P2 + randn(size(X_P2)) * 1e-6; end
end
