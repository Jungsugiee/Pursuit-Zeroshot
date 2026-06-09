function [vel, acc] = get_vel_acc(pos)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% input
% ------
%       pos: vector of Tx2 where 2 is x and y of the specific entity
%
% output
% ------
%       velocity and acceleration of the entity
%
% Computes velocity and acceleration assuming the unit is pixels per unit
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    
    % pad with zeros at the start
    vel = [0 0; diff(pos)];    
    acc = [0 0; diff(vel)];

end