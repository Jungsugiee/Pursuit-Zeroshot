function [smooth_rate, grid_x] = get_matched_smoothing_(var_data, spike_data, min_v, max_v, dt, is_circular, num_knots)
% Gaussian kernel-smoothed tuning curve
    num_pts = 100;
    grid_x = linspace(min_v, max_v, num_pts)';
    smooth_rate = zeros(num_pts, 1);
    range = max_v - min_v;
    sigma = range / num_knots;
    for i = 1:num_pts
        d = abs(var_data - grid_x(i));
        if is_circular
            d = min(d, range - d);
        end
        weights = exp(-0.5 * (d / sigma).^2);
        if sum(weights) < 1e-6
            smooth_rate(i) = 0;
        else
            smooth_rate(i) = sum(weights .* spike_data) / (sum(weights) * dt);
        end
    end
end
