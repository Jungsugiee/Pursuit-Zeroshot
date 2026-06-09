function ang = get_angle(self_pos, self_vel, target_pos)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% input
% ------
%       self_pos: position of self
%       self_vel:
%       target_pos: position of target
%
% output
% ------
%       ang: angle of self to target
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    heading = atan2(self_vel(:,2), self_vel(:,1));
    vec_to_target = target_pos - self_pos;
    angle_target = atan2(vec_to_target(:,2), vec_to_target(:,1));
    ang_diff = angle_target - heading;
    ang = mod(ang_diff + pi, 2*pi) - pi;
end


