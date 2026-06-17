%% Unit Tests for AIN_State_Machine (v2 - 3 modes)
% Modes: 1=Cruise, 2=Stop, 3=GLOSA
% Run this script to verify all decision modes before Simulink integration.

clear; clc;
fprintf('=== AIN_State_Machine v2 Unit Tests ===\n\n');

pass = 0; fail = 0;

% =====================================================================
% MODE 1: Cruise tests
% =====================================================================

%% Test 1: Green light, plenty of time -> Cruise
clear AIN_State_Machine
warmup_phase(6, 3);
[rv, ds, m, ~] = AIN_State_Machine(200, 15, 6, 300, 20, true, 0);
if m == 1 && ds == 9999999 && rv == 20
    fprintf('PASS: Test 1  - Green cruise\n'); pass = pass+1;
else
    fprintf('FAIL: Test 1  - Green cruise (mode=%d, d_safe=%.0f, ref_vel=%.1f)\n', m, ds, rv); fail = fail+1;
end

%% Test 2: Far intersection (ETA > 10s) -> Cruise regardless of phase
clear AIN_State_Machine
% d=300, set_vel=20 -> ETA=15s > 10 -> Cruise
[rv, ds, m, ~] = AIN_State_Machine(300, 15, 3, 50, 20, true, 0);
if m == 1 && ds == 9999999 && rv == 20
    fprintf('PASS: Test 2  - Far intersection cruise\n'); pass = pass+1;
else
    fprintf('FAIL: Test 2  - Far intersection (mode=%d, d_safe=%.0f, ref_vel=%.1f)\n', m, ds, rv); fail = fail+1;
end

%% Test 3: Past intersection (d_int < 0) -> Cruise
clear AIN_State_Machine
[rv, ds, m, ~] = AIN_State_Machine(-10, 15, 3, 100, 20, true, 0);
if m == 1 && ds == 9999999 && rv == 20
    fprintf('PASS: Test 3  - Past intersection cruise\n'); pass = pass+1;
else
    fprintf('FAIL: Test 3  - Past intersection (mode=%d, d_safe=%.0f, ref_vel=%.1f)\n', m, ds, rv); fail = fail+1;
end

%% Test 4: Yellow light, can clear at current speed -> Cruise
clear AIN_State_Machine
warmup_phase(8, 3);
% d=20, v=15 -> ETA_cur=1.33s, t_rem=3s -> can clear
[rv, ds, m, ~] = AIN_State_Machine(20, 15, 8, 30, 20, true, 0);
if m == 1 && ds == 9999999
    fprintf('PASS: Test 4  - Yellow clear cruise\n'); pass = pass+1;
else
    fprintf('FAIL: Test 4  - Yellow clear (mode=%d, d_safe=%.0f, ref_vel=%.1f)\n', m, ds, rv); fail = fail+1;
end

% =====================================================================
% MODE 2: Stop tests
% =====================================================================

%% Test 5: Red light, still red at arrival -> Stop
clear AIN_State_Machine
% d=100, set_vel=20, ETA_set=5s, t_rem=20s (RED), sigma=0 -> GLOSA check
% v_glosa = 100/(20+2.5) = 4.44 < (20-5)=15 -> Stop
[rv, ds, m, ~] = AIN_State_Machine(100, 15, 3, 200, 20, true, 0);
if m == 2 && ds == 100
    fprintf('PASS: Test 5  - Red stop\n'); pass = pass+1;
else
    fprintf('FAIL: Test 5  - Red stop (mode=%d, d_safe=%.0f, ref_vel=%.1f)\n', m, ds, rv); fail = fail+1;
end

%% Test 6: Green will expire before arrival -> Stop
clear AIN_State_Machine
warmup_phase(6, 3);
% d=150, set_vel=20 -> ETA_set=7.5s, t_rem=2s -> ETA > t_rem -> Stop
[rv, ds, m, ~] = AIN_State_Machine(150, 15, 6, 20, 20, true, 0);
if m == 2 && ds == 150
    fprintf('PASS: Test 6  - Green-will-be-red stop\n'); pass = pass+1;
else
    fprintf('FAIL: Test 6  - Green-will-be-red (mode=%d, d_safe=%.0f, ref_vel=%.1f)\n', m, ds, rv); fail = fail+1;
end

%% Test 7: Yellow can't clear -> Stop
clear AIN_State_Machine
warmup_phase(8, 3);
% d=100, v=15 -> ETA_cur=6.67s, t_rem=2s -> can't clear
[rv, ds, m, ~] = AIN_State_Machine(100, 15, 8, 20, 20, true, 0);
if m == 2 && ds == 100
    fprintf('PASS: Test 7  - Yellow can''t clear stop\n'); pass = pass+1;
else
    fprintf('FAIL: Test 7  - Yellow stop (mode=%d, d_safe=%.0f, ref_vel=%.1f)\n', m, ds, rv); fail = fail+1;
end

%% Test 8: High GP uncertainty during V2I loss -> forced Stop
clear AIN_State_Machine
warmup_phase(6, 3);
AIN_State_Machine(100, 15, 6, 300, 20, true, 0);  % anchor d_int_dr
[rv, ds, m, ~] = AIN_State_Machine(100, 15, 6, 300, 20, false, 36);
if m == 2
    fprintf('PASS: Test 8  - High GP uncertainty stop\n'); pass = pass+1;
else
    fprintf('FAIL: Test 8  - GP uncertainty (mode=%d, d_safe=%.0f, ref_vel=%.1f)\n', m, ds, rv); fail = fail+1;
end

%% Test 9: Stopped at red (v=0, d=5m) -> Stop
clear AIN_State_Machine
% d=5, ETA_set=5/20=0.25s < 10 -> not far. RED, sigma=0.
% v_glosa = 5/(t_rem_safe+2.5). t_rem=50s. v_glosa=5/52.5=0.095 < 15 -> Stop
[rv, ds, m, ~] = AIN_State_Machine(5, 0, 3, 500, 20, true, 0);
if m == 2
    fprintf('PASS: Test 9  - Stopped at red\n'); pass = pass+1;
else
    fprintf('FAIL: Test 9  - Stopped at red (mode=%d, ref_vel=%.2f)\n', m, rv); fail = fail+1;
end

%% Test 10: At stop buffer (d_int <= 5m) -> ref_vel = 0
clear AIN_State_Machine
[rv, ~, m, ~] = AIN_State_Machine(4, 2, 3, 500, 20, true, 0);
if rv < 0.01 && m == 2
    fprintf('PASS: Test 10 - At stop buffer, ref_vel=0\n'); pass = pass+1;
else
    fprintf('FAIL: Test 10 - At stop buffer (ref_vel=%.2f, mode=%d)\n', rv, m); fail = fail+1;
end

% =====================================================================
% MODE 3: GLOSA tests
% =====================================================================

%% Test 11: Red light, GLOSA speed within range -> GLOSA
clear AIN_State_Machine
% d=150, set_vel=20, ETA_set=7.5s < 10 -> not far
% RED, t_rem=10s, sigma=0 -> t_rem_safe=10
% v_glosa = 150/(10+2.5) = 12.0, set_vel-5=15, 12>=15? No -> Stop
% Need: v_glosa >= 15. d/(t+2.5) >= 15. With d=150: t+2.5 <= 10, t<=7.5
[rv, ds, m, ~] = AIN_State_Machine(150, 15, 3, 75, 20, true, 0);
% t_rem=7.5, v_glosa=150/10=15.0 >= 15 -> GLOSA
if m == 3 && ds == 150 && abs(rv - 15.0) < 0.5
    fprintf('PASS: Test 11 - GLOSA active (ref_vel=%.1f)\n', rv); pass = pass+1;
else
    fprintf('FAIL: Test 11 - GLOSA (mode=%d, d_safe=%.0f, ref_vel=%.1f)\n', m, ds, rv); fail = fail+1;
end

%% Test 12: GLOSA disabled during V2I loss with moderate GP uncertainty
clear AIN_State_Machine
% Anchor d_int_dr, then call with is_valid=false
AIN_State_Machine(150, 15, 3, 75, 20, true, 0);  % anchor
[rv, ds, m, ~] = AIN_State_Machine(150, 15, 3, 75, 20, false, 9);
% is_valid=false, sigma_std=3 >= SIGMA_MODERATE -> GLOSA disabled
if m == 2
    fprintf('PASS: Test 12 - GLOSA disabled during V2I loss + moderate sigma\n'); pass = pass+1;
else
    fprintf('FAIL: Test 12 - GLOSA+uncertainty (mode=%d, d_safe=%.0f, ref_vel=%.1f)\n', m, ds, rv); fail = fail+1;
end

%% Test 13: GLOSA speed too low -> fallback to Stop
clear AIN_State_Machine
% d=50, RED, t_rem=20s, sigma=0
% v_glosa = 50/(20+2.5) = 2.22. set_vel-5=15. 2.22 < 15 -> Stop
[rv, ds, m, ~] = AIN_State_Machine(50, 15, 3, 200, 20, true, 0);
if m == 2
    fprintf('PASS: Test 13 - GLOSA speed too low -> Stop\n'); pass = pass+1;
else
    fprintf('FAIL: Test 13 - GLOSA fallback (mode=%d, ref_vel=%.1f)\n', m, rv); fail = fail+1;
end

% =====================================================================
% Transition tests
% =====================================================================

%% Test 14: Red -> Green recovery (GLOSA/Stop -> Cruise)
clear AIN_State_Machine
% Start red, confirm green, then check cruise
[~, ~, m1, ~] = AIN_State_Machine(100, 15, 3, 200, 20, true, 0);
warmup_phase(6, 3);
[rv, ds, m2, ~] = AIN_State_Machine(100, 15, 6, 300, 20, true, 0);
% d=100, set_vel=20, ETA=5s, t_rem=30s -> ETA <= t_rem -> Cruise
if m2 == 1 && ds == 9999999
    fprintf('PASS: Test 14 - Red->Green recovery to cruise\n'); pass = pass+1;
else
    fprintf('FAIL: Test 14 - Red->Green recovery (mode=%d, d_safe=%.0f)\n', m2, ds); fail = fail+1;
end

%% Test 15: V2I loss with dead-reckoning then recovery
clear AIN_State_Machine
AIN_State_Machine(50, 15, 3, 100, 20, true, 0);  % anchor at 50m
for k = 1:4
    AIN_State_Machine(50, 15, 3, 100, 20, false, 0);  % dead-reckon
end
% V2I comes back showing past intersection
[rv, ds, m, ~] = AIN_State_Machine(-5, 15, 3, 100, 20, true, 0);
if m == 1 && ds == 9999999 && rv == 20
    fprintf('PASS: Test 15 - V2I loss + dead-reckoning + recovery\n'); pass = pass+1;
else
    fprintf('FAIL: Test 15 - V2I recovery (mode=%d, d_safe=%.0f, ref_vel=%.1f)\n', m, ds, rv); fail = fail+1;
end

% =====================================================================
% Edge cases
% =====================================================================

%% Test 16: Stationary vehicle at intersection, red -> Stop with ref_vel=0
clear AIN_State_Machine
[rv, ~, m, ~] = AIN_State_Machine(3, 0, 3, 100, 20, true, 0);
if m == 2 && rv < 0.01
    fprintf('PASS: Test 16 - Stationary at intersection, ref_vel=0\n'); pass = pass+1;
else
    fprintf('FAIL: Test 16 - Stationary (mode=%d, ref_vel=%.2f)\n', m, rv); fail = fail+1;
end

%% Test 17: Very close to stop line (d=6m), Stop braking profile
clear AIN_State_Machine
% d=6, STOP_BUFFER=5 -> v_brake = sqrt(2*1.5*1) = 1.73
[rv, ~, m, ~] = AIN_State_Machine(6, 10, 3, 500, 20, true, 0);
expected = sqrt(2 * 1.5 * max(0, 6 - 5));  % ~1.73
expected = min(expected, 10);  % clamp to v_cur
if m == 2 && abs(rv - expected) < 0.2
    fprintf('PASS: Test 17 - Close stop braking (ref_vel=%.2f, expected=%.2f)\n', rv, expected); pass = pass+1;
else
    fprintf('FAIL: Test 17 - Close stop braking (mode=%d, ref_vel=%.2f, expected=%.2f)\n', m, rv, expected); fail = fail+1;
end

%% Test 18: d_int exactly at 0 on red -> Stop, ref_vel=0
clear AIN_State_Machine
[rv, ds, m, ~] = AIN_State_Machine(0, 0, 3, 100, 20, true, 0);
if m == 2 && rv < 0.01
    fprintf('PASS: Test 18 - d_int=0 at red, stopped\n'); pass = pass+1;
else
    fprintf('FAIL: Test 18 - d_int=0 (mode=%d, ref_vel=%.2f)\n', m, rv); fail = fail+1;
end

%% Test 19: Phase filter rejects single GREEN spike at red
clear AIN_State_Machine
% phi_confirmed starts RED. Single GREEN must NOT switch.
% d=100, ETA=5s < 10. RED confirmed. t_rem=10s, sigma=0.
% v_glosa=100/12.5=8.0 < 15 -> Stop
[rv, ~, m, ~] = AIN_State_Machine(100, 15, 6, 100, 20, true, 0);
if m == 2
    fprintf('PASS: Test 19 - Phase filter rejects GREEN spike\n'); pass = pass+1;
else
    fprintf('FAIL: Test 19 - Phase filter (mode=%d, ref_vel=%.1f)\n', m, rv); fail = fail+1;
end

%% Test 20: Braking velocity decreases at closer range
clear AIN_State_Machine
[rv_far, ~, ~, ~] = AIN_State_Machine(80, 15, 3, 500, 20, true, 0);
[rv_near, ~, ~, ~] = AIN_State_Machine(30, 15, 3, 500, 20, true, 0);
if rv_far > rv_near
    fprintf('PASS: Test 20 - Braking decreases with range (rv@80=%.1f > rv@30=%.1f)\n', rv_far, rv_near); pass = pass+1;
else
    fprintf('FAIL: Test 20 - Braking range (rv@80=%.1f, rv@30=%.1f)\n', rv_far, rv_near); fail = fail+1;
end

%% Test 21: Mode outputs are only 1, 2, or 3
clear AIN_State_Machine
modes_seen = [];
% Green cruise
warmup_phase(6, 3);
[~,~,m,~] = AIN_State_Machine(200, 15, 6, 300, 20, true, 0); modes_seen(end+1) = m;
% Red stop
clear AIN_State_Machine
[~,~,m,~] = AIN_State_Machine(100, 15, 3, 200, 20, true, 0); modes_seen(end+1) = m;
% GLOSA
clear AIN_State_Machine
[~,~,m,~] = AIN_State_Machine(150, 15, 3, 75, 20, true, 0); modes_seen(end+1) = m;
% Past intersection
clear AIN_State_Machine
[~,~,m,~] = AIN_State_Machine(-5, 15, 3, 100, 20, true, 0); modes_seen(end+1) = m;
% Yellow clear
clear AIN_State_Machine
warmup_phase(8, 3);
[~,~,m,~] = AIN_State_Machine(20, 15, 8, 30, 20, true, 0); modes_seen(end+1) = m;
% High uncertainty
clear AIN_State_Machine
AIN_State_Machine(100, 15, 3, 100, 20, true, 0);
[~,~,m,~] = AIN_State_Machine(100, 15, 3, 100, 20, false, 36); modes_seen(end+1) = m;

if all(modes_seen >= 1) && all(modes_seen <= 3)
    fprintf('PASS: Test 21 - All modes in {1,2,3}: [%s]\n', num2str(modes_seen)); pass = pass+1;
else
    fprintf('FAIL: Test 21 - Invalid modes found: [%s]\n', num2str(modes_seen)); fail = fail+1;
end

%% Test 22: Moderate GP uncertainty reduces t_rem_safe during V2I loss
clear AIN_State_Machine
% GREEN confirmed, then V2I loss with moderate sigma
warmup_phase(6, 3);
AIN_State_Machine(150, 15, 6, 80, 20, true, 0);  % anchor d_int_dr=150
[rv, ds, m, ~] = AIN_State_Machine(150, 15, 6, 80, 20, false, 9);
% is_valid=false, sigma_std=3 -> t_rem_safe = max(0, 8.0 - 1.5) = 6.5
% d_int_dr = 150-1.5=148.5, ETA=148.5/20=7.425 > t_rem_safe(6.5) -> Stop
if m == 2
    fprintf('PASS: Test 22 - Moderate GP shortens green window during V2I loss\n'); pass = pass+1;
else
    fprintf('FAIL: Test 22 - Moderate GP V2I loss (mode=%d, expected 2)\n', m); fail = fail+1;
end

%% Test 23: GLOSA capped at set_vel
clear AIN_State_Machine
% d=150, RED, t_rem=5s, sigma=0
% v_glosa = 150/(5+2.5) = 20.0 = set_vel. Should cap at set_vel
[rv, ds, m, ~] = AIN_State_Machine(150, 15, 3, 50, 20, true, 0);
if m == 3 && rv <= 20
    fprintf('PASS: Test 23 - GLOSA capped at set_vel (ref_vel=%.1f)\n', rv); pass = pass+1;
else
    fprintf('FAIL: Test 23 - GLOSA cap (mode=%d, ref_vel=%.1f)\n', m, rv); fail = fail+1;
end

%% Test 24: Green wave maintained despite single RED noise spike
clear AIN_State_Machine
warmup_phase(6, 3);  % Confirm GREEN
% Single RED spike — phi_confirmed should stay GREEN
[rv, ~, m, ~] = AIN_State_Machine(100, 15, 3, 300, 20, true, 0);
% d=100, set_vel=20, ETA=5s, t_rem=30s, GREEN confirmed -> Cruise
if m == 1 && rv == 20
    fprintf('PASS: Test 24 - Green wave maintained through RED spike\n'); pass = pass+1;
else
    fprintf('FAIL: Test 24 - Green wave (mode=%d, rv=%.1f)\n', m, rv); fail = fail+1;
end

%% Test 25: Stop mode never accelerates (ref_vel <= v_ego)
clear AIN_State_Machine
% d=50, v=5, RED, sigma=0, t_rem=50s
% v_glosa = 50/52.5 = 0.95 < 15 -> Stop
% v_brake = sqrt(2*1.5*45) = 11.6. Clamped to min(11.6, 5) = 5
[rv, ~, m, ~] = AIN_State_Machine(50, 5, 3, 500, 20, true, 0);
if m == 2 && rv <= 5
    fprintf('PASS: Test 25 - Stop never accelerates (ref_vel=%.1f <= v_ego=5)\n', rv); pass = pass+1;
else
    fprintf('FAIL: Test 25 - Stop accel clamp (mode=%d, ref_vel=%.1f)\n', m, rv); fail = fail+1;
end

% =====================================================================
% State transition tests (red stop -> green cruise)
% =====================================================================

%% Test 26: Stopped at red (d=5, v=0), green confirmed -> Cruise at set_vel
clear AIN_State_Machine
% Stop at red first
for k = 1:5
    AIN_State_Machine(5, 0, 3, 200, 20, true, 0);
end
% Confirm green (3 steps)
warmup_phase(6, 3);
% Now check: d=5, v=0, GREEN confirmed, t_rem=25s
[rv, ds, m, ~] = AIN_State_Machine(5, 0, 6, 250, 20, true, 0);
if m == 1 && rv == 20 && ds == 9999999
    fprintf('PASS: Test 26 - Red stop -> green cruise (ref_vel=%.1f, mode=%d)\n', rv, m); pass = pass+1;
else
    fprintf('FAIL: Test 26 - Red->green transition (mode=%d, ref_vel=%.1f, d_safe=%.0f)\n', m, rv, ds); fail = fail+1;
end

%% Test 27: Stopped at red (d=3, v=0), green confirmed -> Cruise (within STOP_BUFFER)
clear AIN_State_Machine
for k = 1:5
    AIN_State_Machine(3, 0, 3, 200, 20, true, 0);
end
warmup_phase(6, 3);
[rv, ds, m, ~] = AIN_State_Machine(3, 0, 6, 250, 20, true, 0);
if m == 1 && rv == 20 && ds == 9999999
    fprintf('PASS: Test 27 - Stopped within buffer, green -> cruise\n'); pass = pass+1;
else
    fprintf('FAIL: Test 27 - Within buffer green (mode=%d, ref_vel=%.1f)\n', m, rv); fail = fail+1;
end

%% Test 28: Green at stop buffer with HIGH GP uncertainty -> still cruises
clear AIN_State_Machine
% sigma_pred_sq=36 -> sigma_std=6 >= SIGMA_HIGH -> t_rem_safe=0
% Without d_int<=STOP_BUFFER fix: ETA(0.25)>0 -> Mode 2 (BUG!)
% With fix: d_int(4)<=STOP_BUFFER(5) -> Mode 1 regardless
for k = 1:5
    AIN_State_Machine(4, 0, 3, 200, 20, true, 0);
end
warmup_phase(6, 3);
[rv, ds, m, ~] = AIN_State_Machine(4, 0, 6, 250, 20, true, 36);
if m == 1 && rv == 20 && ds == 9999999
    fprintf('PASS: Test 28 - Green at buffer w/ high sigma -> cruise\n'); pass = pass+1;
else
    fprintf('FAIL: Test 28 - Green+sigma at buffer (mode=%d, ref_vel=%.1f)\n', m, rv); fail = fail+1;
end

%% Test 29: Green at stop buffer with small t_rem -> still cruises
clear AIN_State_Machine
% t_change_ds=3 -> t_rem=0.3s. ETA_set=5/20=0.25s. 0.25<=0.3 -> Mode 1
% But if t_rem=1 (0.1s): ETA(0.25)>0.1 -> Mode 2 without the fix
% With fix: d_int(5)<=STOP_BUFFER(5) -> Mode 1
for k = 1:5
    AIN_State_Machine(5, 0, 3, 200, 20, true, 0);
end
warmup_phase(6, 3);
[rv, ds, m, ~] = AIN_State_Machine(5, 0, 6, 1, 20, true, 0);
if m == 1 && rv == 20 && ds == 9999999
    fprintf('PASS: Test 29 - Green at buffer w/ tiny t_rem -> cruise\n'); pass = pass+1;
else
    fprintf('FAIL: Test 29 - Green+tiny t_rem (mode=%d, ref_vel=%.1f)\n', m, rv); fail = fail+1;
end

%% Test 30: Yellow at stop buffer -> cruise through (can't stop)
clear AIN_State_Machine
warmup_phase(8, 3);
% d=4, v=8, YELLOW. d_int(4) <= STOP_BUFFER(5) -> Cruise
[rv, ds, m, ~] = AIN_State_Machine(4, 8, 8, 10, 20, true, 0);
if m == 1 && ds == 9999999
    fprintf('PASS: Test 30 - Yellow at stop buffer -> cruise through\n'); pass = pass+1;
else
    fprintf('FAIL: Test 30 - Yellow at buffer (mode=%d, ref_vel=%.1f)\n', m, rv); fail = fail+1;
end

%% Test 31: Full cycle simulation: approach red, stop, green, resume
clear AIN_State_Machine
% Phase 1: Approach red light
for k = 1:10
    d = max(5, 80 - 15*0.1*k);
    AIN_State_Machine(d, 15, 3, 200, 20, true, 0);
end
% Phase 2: Stopped at red (d=5, v=0)
for k = 1:20
    [~, ~, m_red, ~] = AIN_State_Machine(5, 0, 3, 200, 20, true, 0);
end
% Phase 3: Light changes to green, confirm over 3 steps
AIN_State_Machine(5, 0, 6, 300, 20, true, 0);
AIN_State_Machine(5, 0, 6, 299, 20, true, 0);
AIN_State_Machine(5, 0, 6, 298, 20, true, 0);
% Phase 4: Green confirmed, check cruise
[rv, ds, m_green, ~] = AIN_State_Machine(5, 0, 6, 297, 20, true, 0);
if m_red == 2 && m_green == 1 && rv == 20 && ds == 9999999
    fprintf('PASS: Test 31 - Full cycle: red stop -> green cruise\n'); pass = pass+1;
else
    fprintf('FAIL: Test 31 - Full cycle (m_red=%d, m_green=%d, rv=%.1f)\n', m_red, m_green, rv); fail = fail+1;
end

%% Test 32: Red at stop buffer stays stopped (d_int<=STOP_BUFFER does NOT apply to RED)
clear AIN_State_Machine
[rv, ~, m, ~] = AIN_State_Machine(4, 0, 3, 200, 20, true, 0);
if m == 2 && rv < 0.01
    fprintf('PASS: Test 32 - Red at stop buffer -> stays stopped\n'); pass = pass+1;
else
    fprintf('FAIL: Test 32 - Red at buffer (mode=%d, ref_vel=%.2f)\n', m, rv); fail = fail+1;
end

% =====================================================================
% Stopped-on-green override & GP bypass tests
% =====================================================================

%% Test 33: Stopped on GREEN with V2I loss + high sigma -> STILL cruises
clear AIN_State_Machine
% Confirm GREEN, anchor, then V2I drops with high sigma while stopped
warmup_phase(6, 3);
AIN_State_Machine(5.1, 0.5, 6, 300, 20, true, 0);  % anchor at d=5.1
[rv, ds, m, ~] = AIN_State_Machine(5.1, 0, 6, 300, 20, false, 36);
% is_valid=false, sigma=6 (HIGH). Step 5b: light=GREEN, v=0 < 1 -> Mode 1!
% The stopped-on-green override fires BEFORE the sigma override.
if m == 1 && rv == 20 && ds == 9999999
    fprintf('PASS: Test 33 - Stopped on green + V2I loss + high sigma -> cruise\n'); pass = pass+1;
else
    fprintf('FAIL: Test 33 - Stopped+green+sigma (mode=%d, ref_vel=%.1f)\n', m, rv); fail = fail+1;
end

%% Test 34: Stopped on GREEN with d_int slightly > STOP_BUFFER -> cruises
clear AIN_State_Machine
% d=5.5 (> STOP_BUFFER=5.0), v=0, GREEN confirmed
warmup_phase(6, 3);
[rv, ds, m, ~] = AIN_State_Machine(5.5, 0, 6, 300, 20, true, 0);
% Step 5b: light=GREEN, v=0 < 1 -> Mode 1 regardless of d_int
if m == 1 && rv == 20
    fprintf('PASS: Test 34 - Stopped on green d_int=5.5 (> STOP_BUFFER) -> cruise\n'); pass = pass+1;
else
    fprintf('FAIL: Test 34 - Stopped d>buffer (mode=%d, ref_vel=%.1f)\n', m, rv); fail = fail+1;
end

%% Test 35: V2I valid -> GP sigma does NOT degrade t_rem (moving vehicle)
clear AIN_State_Machine
warmup_phase(6, 3);
% d=150, v=15, GREEN, t_rem=8.0s, sigma_pred_sq=36 (sigma=6, SIGMA_HIGH)
% is_valid=true -> t_rem_safe = t_rem = 8.0 (sigma ignored!)
% ETA = 150/20 = 7.5 <= 8.0 -> Mode 1 (cruise)
[rv, ds, m, ~] = AIN_State_Machine(150, 15, 6, 80, 20, true, 36);
if m == 1 && rv == 20
    fprintf('PASS: Test 35 - V2I valid: high sigma does not affect t_rem_safe\n'); pass = pass+1;
else
    fprintf('FAIL: Test 35 - V2I valid+sigma (mode=%d, expected 1)\n', m); fail = fail+1;
end

%% Test 36: GLOSA available when V2I valid despite moderate sigma
clear AIN_State_Machine
% d=150, RED, t_rem=7.5s, sigma=3 (moderate), is_valid=true
% With V2I valid: glosa_ok = true (sigma bypass), t_rem_safe = 7.5
% v_glosa = 150/(7.5+2.5) = 15.0 >= 15 -> GLOSA
[rv, ds, m, ~] = AIN_State_Machine(150, 15, 3, 75, 20, true, 9);
if m == 3
    fprintf('PASS: Test 36 - GLOSA works with V2I valid + moderate sigma\n'); pass = pass+1;
else
    fprintf('FAIL: Test 36 - GLOSA V2I valid (mode=%d, expected 3)\n', m); fail = fail+1;
end

%% Test 37: Moving vehicle on GREEN with V2I loss + high sigma -> STILL stops
clear AIN_State_Machine
% Verify that moving vehicles (v >= 1) still get sigma override
warmup_phase(6, 3);
AIN_State_Machine(100, 15, 6, 300, 20, true, 0);  % anchor
[rv, ds, m, ~] = AIN_State_Machine(100, 15, 6, 300, 20, false, 36);
% v=15 >= 1.0 -> step 5b skipped. Step 5c: V2I loss + high sigma -> Mode 2
if m == 2
    fprintf('PASS: Test 37 - Moving + V2I loss + high sigma -> stop (safety)\n'); pass = pass+1;
else
    fprintf('FAIL: Test 37 - Moving+sigma (mode=%d, expected 2)\n', m); fail = fail+1;
end

%% Summary
fprintf('\n=== Results: %d/%d passed ===\n', pass, pass+fail);
if fail == 0
    fprintf('All tests passed!\n');
else
    fprintf('%d test(s) failed.\n', fail);
end

%% Local helper function
function warmup_phase(phi, n)
    for k = 1:n
        AIN_State_Machine(500, 15, phi, 300, 20, true, 0);
    end
end
