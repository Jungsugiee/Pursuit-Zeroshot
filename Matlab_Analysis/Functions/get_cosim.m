function cs = get_cosim(v1, v2)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% input
% ------
%       v1: vector
%       v2: vector
%
% output
% ------
%       cs: cosine similarity of vector v1 and v2
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    
    dot_prod = dot(v1, v2, 2);
    norm_v1 = vecnorm(v1, 2, 2);
    norm_v2 = vecnorm(v2, 2, 2);
    
    % prevent dividing by zero
    norm_v1(norm_v1 == 0) = eps;
    norm_v2(norm_v2 == 0) = eps;
    
    cs = dot_prod ./ (norm_v1 .* norm_v2);
end