%% AIN MPC Setup -- Velocity-Tracking with Distance Safety Constraint
%
% The MPC is simplified to track a SINGLE velocity reference from the
% AIN_State_Machine. All go/stop/GLOSA decisions are made upstream.
%
% States:  x = [position; velocity]   (position for constraint propagation)
% Outputs: y = [velocity]             (single output via custom OutputFcn)
% Inputs:  u = [acceleration]
% Params:  {d_safe}                   (single parameter from state machine)

nx = 2;   % States: [position; velocity]
ny = 1;   % Output: [velocity] (custom OutputFcn selects x(2))
nu = 1;   % Input:  [acceleration]

nlobj = nlmpc(nx, ny, nu);

%% 1. Prediction Model
Ts = 0.1;                      % 10 Hz, matches V2I and Simulink rate
nlobj.Ts = Ts;
nlobj.PredictionHorizon = 30;  % 3.0s lookahead
nlobj.ControlHorizon = 10;     % 1.0s control freedom

% State transition: discrete double-integrator
nlobj.Model.StateFcn = @(x, u, d_safe) ...
    [x(1) + x(2)*Ts + 0.5*u(1)*Ts^2; ...
     x(2) + u(1)*Ts];

nlobj.Model.IsContinuousTime = false;

% Output function: y = x(2) only (velocity)
nlobj.Model.OutputFcn = @(x, u, d_safe) x(2);

%% 2. Cost Function Weights
nlobj.Weights.OutputVariables = 2.0;            % High: prioritize velocity tracking
nlobj.Weights.ManipulatedVariables = 0.05;      % Low: allow sustained braking
nlobj.Weights.ManipulatedVariablesRate = 0.8;    % Low: MPC must track dropping reference, not preserve smoothness

%% 3. Hard Constraints
nlobj.MV(1).Min = -3.0;   % Headroom above constraint envelope (2.5 m/s^2)
nlobj.MV(1).Max =  3.0;   % Max acceleration (m/s^2)
nlobj.OV(1).Min =  0;     % No reverse (velocity >= 0)
nlobj.OV(1).Max = 20;     % Speed cap ~72 km/h

%% 4. Custom Inequality Constraint (kinematic braking envelope)
nlobj.Model.NumberOfParameters = 1;  % {d_safe}
nlobj.Optimization.CustomIneqConFcn = 'intersectionConstraints';

%% 5. Solver Settings
nlobj.Optimization.SolverOptions.MaxIterations = 75;

%% 6. Validation
x0 = [0; 15];   % Starting: position=0, velocity=15 m/s
u0 = 0;
ref0 = 15;      % Cruising at 15 m/s

fprintf('Validating with d_safe=9999999 (cruising, no constraint)...\n');
validateFcns(nlobj, x0, u0, [], {9999999}, ref0);

fprintf('Validating with d_safe=100 (stopping, 100m away)...\n');
validateFcns(nlobj, x0, u0, [], {100}, ref0);

fprintf('Validating with d_safe=20 (stopping, 20m away)...\n');
validateFcns(nlobj, x0, u0, [], {20}, ref0);

%% 7. Create Parameter Bus for Simulink
% NOTE: Update blockPath to match your MPC block location in the model
blockPath = 'CAVSys_AIN_TestHarness/AIN Subsystem/Nonlinear MPC Controller';
paramValues = {9999999};  % Nominal: unconstrained

try
    createParameterBus(nlobj, blockPath, 'AINmpcParamsBus', paramValues);
catch ME
    fprintf('\n[!] createParameterBus skipped: %s\n', ME.message);
    fprintf('    Open AIN_research.slx in Simulink first, then run:\n');
    fprintf('    createParameterBus(nlobj, ''<block path>'', ''AINmpcParamsBus'', {9999999});\n');
    fprintf('    To find the block path: right-click MPC block -> Properties -> look at block path.\n');
end

fprintf('\n=== AIN MPC Setup Complete ===\n');
fprintf('  Architecture: Velocity-only tracking + distance safety constraint\n');
fprintf('  Ts = %.2fs | Np = %d (%.1fs) | Nc = %d\n', ...
    Ts, nlobj.PredictionHorizon, nlobj.PredictionHorizon*Ts, nlobj.ControlHorizon);
fprintf('  Output: velocity only (ny=1, custom OutputFcn)\n');
fprintf('  Parameters: 1 (d_safe from state machine)\n');
fprintf('  Weights: OV=%.1f, MV=%.1f, MVRate=%.1f\n', ...
    nlobj.Weights.OutputVariables, nlobj.Weights.ManipulatedVariables, ...
    nlobj.Weights.ManipulatedVariablesRate);
fprintf('  Accel limits: [%.1f, %.1f] m/s^2\n', nlobj.MV(1).Min, nlobj.MV(1).Max);
fprintf('================================\n');
