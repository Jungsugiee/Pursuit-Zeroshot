function [y, x] = spline_1d_plot(param, cpts, s)
    % Evaluate the fitted 1D spline on a dense grid over [cpts(1), cpts(end)].
    S = [-s 2-s s-2 s; 2*s s-3 3-2*s -s; -s 0 s 0; 0 1 0 0];
    bin1 = cpts(2) - cpts(1);
    bin2 = cpts(end) - cpts(end-1);
    cpts_all = [cpts(1)-bin1, cpts, cpts(end)+bin2];
    num_c_pts = length(cpts_all);
    x = linspace(cpts(1)+0.01, cpts(end)-0.01, 50);
    y = nan(size(x));
    for i = 1:length(x)
        nearest_c_pt_index = max(find(cpts_all < x(i)));
        nearest_c_pt_time  = cpts_all(nearest_c_pt_index);
        next_c_pt_time     = cpts_all(nearest_c_pt_index + 1);
        u = (x(i) - nearest_c_pt_time) / (next_c_pt_time - nearest_c_pt_time);
        p = [u^3, u^2, u, 1] * S;
        row_vec = [zeros(1, nearest_c_pt_index-2), p, zeros(1, num_c_pts-4-(nearest_c_pt_index-2))];
        y(i) = row_vec * param';
    end
end
