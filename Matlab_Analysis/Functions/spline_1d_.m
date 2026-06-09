function [X, cpts_all] = spline_1d_(y, cpts, s)
% Linear 1D spline basis (Catmull-Rom)
    S = [-s 2-s s-2 s; 2*s s-3 3-2*s -s; -s 0 s 0; 0 1 0 0];
    bin1 = cpts(2) - cpts(1);
    bin2 = cpts(end) - cpts(end-1);
    cpts_all = [cpts(1)-bin1 cpts cpts(end)+bin2];
    X = zeros(length(y), length(cpts_all));
    num_c_pts = length(cpts_all);
    for i = 1:length(y)
        nearest_c_pt_index = max(find(cpts_all < y(i))); %#ok<MXFND>
        nearest_c_pt_time = cpts_all(nearest_c_pt_index);
        next_c_pt_time = cpts_all(nearest_c_pt_index+1);
        u = (y(i) - nearest_c_pt_time) / (next_c_pt_time - nearest_c_pt_time);
        p = [u^3 u^2 u 1] * S;
        X(i,:) = [zeros(1, nearest_c_pt_index-2) p zeros(1, num_c_pts-4-(nearest_c_pt_index-2))];
    end
end




