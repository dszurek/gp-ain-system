function cineq = intersectionConstraints(x, u, e, data, d_safe)
% INTERSECTIONCONSTRAINTS  Kinematic braking envelope for AIN MPC
%
% Single-parameter, branch-free constraint. The state machine upstream
% sets d_safe = 9999999 when no stopping is needed (constraint trivially
% satisfied) and d_safe = actual distance when stopping IS needed.
%
% Physics: to stop from velocity v in distance d requires:
%   d >= v^2 / (2*a_brake)
% Rearranged as inequality constraint (must be <= 0):
%   v - sqrt(2 * a_brake * d_rem) <= 0

    Np = data.PredictionHorizon;
    cineq = zeros(Np, 1);

    % Braking parameters
    a_brake = 2.5;      % Between ref curve max (2.0) and actuator limit (3.0)
    d_margin = 5.0;     % Stop 5m before the line (matches STOP_BUFFER)

    % Absolute stop line position = ego position at step 0 + relative distance
    p_stop = x(1,1) + d_safe;

    for k = 1:Np
        % Remaining distance from predicted position to stop line
        d_rem = max(0, p_stop - x(k,1) - d_margin);

        % Kinematic braking envelope
        % When d_safe = 9999999 -> d_rem ~ 10M -> envelope ~ 7071 m/s (trivial)
        % When d_rem = 0        -> envelope = 0 (must be stopped)
        v_envelope = sqrt(2 * a_brake * d_rem);

        % Constraint: v(k) - v_envelope <= 0
        cineq(k) = x(k,2) - v_envelope;
    end
end
