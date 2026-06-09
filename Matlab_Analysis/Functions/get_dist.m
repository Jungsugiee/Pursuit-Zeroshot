function d = get_dist(pos1, pos2)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% input
% ------
%       pos1: position of entity 1
%       pos2: position of entity 2
%
% output
% ------
%       d: distance of entity 1 to entity 2
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    diff_pos = pos1 - pos2;
    d = sqrt(diff_pos(:,1).^2 + diff_pos(:,2).^2);
end