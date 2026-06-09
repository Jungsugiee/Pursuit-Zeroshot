function X = spline_1d_circ_(y, cpts, s)
% Circular 1D spline basis (wraps 0 to 2*pi)
    S = [-s 2-s s-2 s; 2*s s-3 3-2*s -s; -s 0 s 0; 0 1 0 0];
    X = zeros(length(y), length(cpts));
    for i = 1:length(y)
        if y(i) > 0
            nearest_c_pt_index = max(find(cpts < y(i))); %#ok<MXFND>
            nearest_c_pt_time = cpts(nearest_c_pt_index);
        else
            nearest_c_pt_index = numel(cpts);
            nearest_c_pt_time = cpts(nearest_c_pt_index);
        end
        if y(i) > cpts(end) || y(i) == 0
            next_c_pt_time = cpts(1);
        else
            next_c_pt_time = cpts(nearest_c_pt_index+1);
        end
        u = mod(y(i) - nearest_c_pt_time, pi) / mod(next_c_pt_time - nearest_c_pt_time, pi);
        p = [u^3 u^2 u 1] * S;
        temp_x = [p zeros(1, numel(cpts)-4)];
        X(i,:) = circshift(temp_x, [0, nearest_c_pt_index-2]);
    end
end