function [ref_vel, d_safe, mode, d_int_dr_out] = AIN_State_Machine(d_int_raw, v_ego, ...
    phi_raw, t_change_ds, set_vel, is_valid, sigma_pred_sq)
%#codegen
% AIN_STATE_MACHINE  Decision logic for AIN MPC
%
% Modes:
%   1 = Cruise   (track set_vel, no distance constraint)
%   2 = Stop     (braking profile toward stop line)
%   3 = GLOSA    (speed advisory to arrive after green)
%
% Decision priority:
%   1. Past intersection           → Cruise
%   2. Confirmed GREEN             → Cruise  (unconditional — before any sigma check)
%   3. Far from intersection       → Cruise
%   4. High GP uncertainty (Y/R)   → Stop
%   5. YELLOW phase logic          → Cruise or Stop
%   6. RED phase logic             → GLOSA or Stop

% --- Constants ---
Ts = 0.1;                      % 10 Hz sample rate
PHASE_CONFIRM_STEPS = 3;       % 0.3s filter
STOP_BUFFER = 0.5;             % Stop 0.5m before line
GLOSA_BUFFER = 2.5;            % Arrive 2.5s after green
GLOSA_SPEED_MARGIN = 5.0;      % Max speed reduction for GLOSA (m/s)
TARGET_DECEL = 1.5;            % Braking curve deceleration (m/s^2)
ETA_FAR_THRESH = 10.0;         % Far from intersection threshold (s)
SIGMA_HIGH = 5.0;              % High uncertainty threshold
SIGMA_MODERATE = 2.0;          % Moderate uncertainty threshold

% --- Persistent state ---
persistent d_int_dr phi_confirmed phi_pending phi_count committed_stop
if isempty(d_int_dr)
    d_int_dr = 9999999;
    phi_confirmed = -1;         % Uninitialized (accept first reading)
    phi_pending = -1;
    phi_count = 0;
    committed_stop = false;
end

% =====================================================================
% STEP 1: Distance (dead-reckoning during V2I loss)
% =====================================================================
if is_valid
    d_int = d_int_raw;
    d_int_dr = d_int_raw;
else
    d_int_dr = d_int_dr - v_ego * Ts;
    d_int = max(0, d_int_dr);
end
d_int_dr_out = d_int;

% =====================================================================
% STEP 2: Phase confirmation filter (3 consecutive identical readings)
% =====================================================================
if phi_confirmed < 0
    % First reading: accept immediately (no prior data to filter against)
    phi_confirmed = phi_raw;
    phi_pending = phi_raw;
    phi_count = 0;
elseif phi_raw == phi_confirmed
    phi_count = 0;
elseif phi_raw == phi_pending
    phi_count = phi_count + 1;
    if phi_count >= PHASE_CONFIRM_STEPS
        phi_confirmed = phi_raw;
        phi_count = 0;
    end
else
    phi_pending = phi_raw;
    phi_count = 1;
end

% Map phase codes: 6=Green→1, 3=Red→0, 8=Yellow→2
if phi_confirmed == 6
    light = 1;      % GREEN
elseif phi_confirmed == 8
    light = 2;      % YELLOW
else
    light = 0;      % RED (default for unknown)
end

% Confirmed GREEN clears committed stop
if light == 1
    committed_stop = false;
end

% =====================================================================
% STEP 3: Precompute timing and ETA
% =====================================================================
t_rem = t_change_ds / 10.0;
v_cur = max(0, v_ego);

sigma_std = sqrt(max(0, sigma_pred_sq));
if is_valid
    t_rem_safe = t_rem;
else
    if sigma_std >= SIGMA_HIGH
        t_rem_safe = 0;
    elseif sigma_std >= SIGMA_MODERATE
        t_rem_safe = max(0, t_rem - 0.5 * sigma_std);
    else
        t_rem_safe = t_rem;
    end
end

if set_vel > 0.5
    ETA_set = d_int / set_vel;
else
    ETA_set = 1e6;
end
if v_cur > 0.5
    ETA_cur = d_int / v_cur;
else
    ETA_cur = 1e6;
end

% =====================================================================
% STEP 4: Decision tree
% =====================================================================

% --- 4a: Past intersection → Cruise ---
if d_int < 0
    ref_vel = set_vel;
    d_safe  = 9999999;
    mode    = 1;
    return;
end

% --- 4b: Confirmed GREEN → always Cruise ---
% The phase filter guarantees GREEN with high confidence (3 consecutive
% readings). Green means go — do NOT gate on V2I validity, GP
% uncertainty, or ETA. This MUST come before any sigma/validity check
% to prevent is_valid flickering from injecting Stop frames.
if light == 1
    ref_vel = set_vel;
    d_safe  = 9999999;
    mode    = 1;
    return;
end

% --- 4b.5: Committed stop — hold at line until confirmed GREEN ---
% Once committed, noisy distance inflation cannot produce forward motion.
% Only confirmed GREEN (above) can release this latch.
if committed_stop
    ref_vel = 0;
    d_safe  = max(0, d_int_dr);
    mode    = 2;
    return;
end

% === From here: YELLOW or RED only ===

% --- 4c: Far from intersection → Cruise ---
if ETA_set >= ETA_FAR_THRESH
    ref_vel = set_vel;
    d_safe  = 9999999;
    mode    = 1;
    return;
end

% --- 4d: High GP uncertainty during V2I loss → forced Stop ---
if ~is_valid && sigma_std >= SIGMA_HIGH
    ref_vel = stop_braking_vel(d_int, set_vel, v_cur, STOP_BUFFER, TARGET_DECEL);
    d_safe  = d_int;
    mode    = 2;
    ref_vel = clamp_stop(ref_vel, v_cur, d_int, STOP_BUFFER);
    ref_vel = max(0, min(set_vel, ref_vel));
    d_safe  = max(0, d_safe);
    return;
end

% --- 4e: YELLOW ---
if light == 2
    if d_int <= STOP_BUFFER || ETA_cur <= t_rem_safe
        ref_vel = set_vel;
        d_safe  = 9999999;
        mode    = 1;
    else
        ref_vel = stop_braking_vel(d_int, set_vel, v_cur, STOP_BUFFER, TARGET_DECEL);
        d_safe  = d_int;
        mode    = 2;
    end

% --- 4f: RED ---
else
    glosa_ok = (is_valid || sigma_std < SIGMA_MODERATE) && t_rem_safe > 0;
    if glosa_ok
        v_glosa = d_int / (t_rem_safe + GLOSA_BUFFER);
        if v_glosa >= (set_vel - GLOSA_SPEED_MARGIN) && v_glosa > 0
            ref_vel = min(set_vel, v_glosa);
            d_safe  = d_int;
            mode    = 3;
        else
            ref_vel = stop_braking_vel(d_int, set_vel, v_cur, STOP_BUFFER, TARGET_DECEL);
            d_safe  = d_int;
            mode    = 2;
        end
    else
        ref_vel = stop_braking_vel(d_int, set_vel, v_cur, STOP_BUFFER, TARGET_DECEL);
        d_safe  = d_int;
        mode    = 2;
    end
end

% =====================================================================
% STEP 5: Final clamping
% =====================================================================
if mode == 2
    ref_vel = clamp_stop(ref_vel, v_cur, d_int, STOP_BUFFER);
end
ref_vel = max(0, min(set_vel, ref_vel));
d_safe  = max(0, d_safe);

% Latch committed stop when in stop mode and close to the stop line.
% Threshold of STOP_BUFFER + 1m gives margin for noisy distance readings.
if mode == 2 && d_int <= (STOP_BUFFER + 1.0)
    committed_stop = true;
end

end

% =====================================================================
% Local: Stop-mode velocity clamp
% =====================================================================
function v = clamp_stop(ref_vel, v_cur, d_int, STOP_BUFFER)
    if d_int <= STOP_BUFFER
        v = 0;
    else
        v = min(ref_vel, v_cur);  % Never accelerate toward red/yellow
    end
end

% =====================================================================
% Local: Kinematic braking velocity profile
% =====================================================================
function v = stop_braking_vel(d_int, set_vel, ~, STOP_BUFFER, TARGET_DECEL)
    v_brake = sqrt(2 * TARGET_DECEL * max(0, d_int - STOP_BUFFER));
    v = min(set_vel, v_brake);
end
