%% Train Gaussian Process for AIN SPAT Prediction
% This script loads ground truth and noisy logs to train a GP model
% for predicting t_change_ds during V2I radio drops.
%
% The GP uses 5 features that are ALL AVAILABLE during a V2I drop:
%   1. v_ego        - ego velocity (from CAN, always available)
%   2. d_int_dr     - dead-reckoned distance (computed from last known d_int)
%   3. phi_last     - last known phase (held/frozen value)
%   4. t_ds_last    - last known t_change_ds (held/frozen value)
%   5. delta_t      - time since last valid V2I update (staleness indicator)
%
% The key insight: delta_t tells the GP how stale the data is. When
% delta_t=0, held values are fresh. As delta_t grows, the GP learns
% that t_ds_last needs decrementing and phi_last may have transitioned.

clear; clc;

%% 1. Configuration & Loading
file_clean = 'ain_logs.csv';
file_noisy = 'ain_logs_noisy.csv';

% Column indices (1-based for MATLAB readmatrix)
idx_phase = 6;      % current_phase_1 (3=Red, 6=Green, 8=Yellow)
idx_dist = 9;       % intersection_distance_m_1 (meters)
idx_speed = 18;     % sim_ego_speed_mps (m/s)
idx_time_next = 21; % time_next_phase_ds_1 (deciseconds)

fprintf('Loading CSV files...\n');

data_clean = readmatrix(file_clean, 'NumHeaderLines', 28);
data_noisy = readmatrix(file_noisy, 'NumHeaderLines', 28);

%% 2. Data Preprocessing
Ts = 0.1;  % 10 Hz sample rate
N = size(data_noisy, 1);

% Extract raw noisy columns BEFORE fillmissing (to detect drops)
v_ego_raw   = data_noisy(:, idx_speed);
d_int_raw   = data_noisy(:, idx_dist);
phi_raw     = data_noisy(:, idx_phase);
t_ds_raw    = data_noisy(:, idx_time_next);

% Extract target from clean data
t_ds_true   = data_clean(:, idx_time_next);

% Determine which rows have valid (non-NaN) V2I data
is_valid_row = ~isnan(t_ds_raw);

% Apply fillmissing to get "last known" held values (simulating stale data)
d_int_held = fillmissing(d_int_raw, 'previous');
phi_last   = fillmissing(phi_raw, 'previous');
t_ds_last  = fillmissing(t_ds_raw, 'previous');
v_ego      = fillmissing(v_ego_raw, 'previous');

%% 2b. Construct delta_t and dead-reckoned distance
% delta_t: seconds since last valid V2I update (critical staleness feature)
delta_t = zeros(N, 1);
for i = 2:N
    if is_valid_row(i)
        delta_t(i) = 0;
    else
        delta_t(i) = delta_t(i-1) + Ts;
    end
end

% Dead-reckoned distance: simulate what the vehicle computes during drops
% Start from last valid d_int, subtract v_ego*Ts each dropped step
d_int_dr = d_int_held;  % Initialize from held values
for i = 2:N
    if ~is_valid_row(i)
        d_int_dr(i) = max(0, d_int_dr(i-1) - v_ego(i) * Ts);
    end
end

%% 3. Assemble Feature Matrix (5 features)
% Filter out rows with remaining NaNs (e.g., very start of file)
valid_idx = ~isnan(t_ds_true) & ~isnan(d_int_dr) & ~isnan(t_ds_last) ...
            & ~isnan(phi_last) & ~isnan(v_ego);

X_train = [v_ego(valid_idx), ...       % Feature 1: ego velocity
           d_int_dr(valid_idx), ...     % Feature 2: dead-reckoned distance
           phi_last(valid_idx), ...     % Feature 3: last known phase
           t_ds_last(valid_idx), ...    % Feature 4: last known t_change_ds
           delta_t(valid_idx)];         % Feature 5: staleness (seconds)
Y_train = t_ds_true(valid_idx);

fprintf('Training samples: %d (of %d total, %d dropped)\n', ...
    sum(valid_idx), N, sum(~is_valid_row));
fprintf('Feature dimensions: %d\n', size(X_train, 2));

%% 4. Train Gaussian Process Model
fprintf('Training Gaussian Process (ARD Squared Exponential)...\n');
% ARD kernel weights each feature differently -- delta_t should get
% high relevance as it's the primary indicator of prediction quality.
gprMdl = fitrgp(X_train, Y_train, ...
    'KernelFunction', 'ardsquaredexponential', ...
    'BasisFunction', 'constant', ...
    'Standardize', true);

%% 5. Save for Simulink
feature_names = {'v_ego', 'd_int_dr', 'phi_last', 't_ds_last', 'delta_t'};
save('v2i_training_data.mat', 'X_train', 'Y_train', 'feature_names');
save('gpModel.mat', 'gprMdl');

fprintf('Success! Model saved to gpModel.mat\n');
fprintf('Features: %s\n', strjoin(feature_names, ', '));

%% 6. Visualization (Verification)
[y_pred, y_sd] = predict(gprMdl, X_train);

figure('Position', [100 100 1200 500]);

% Plot 1: Prediction vs ground truth
subplot(1,2,1);
plot(Y_train, 'b', 'LineWidth', 1.5); hold on;
plot(y_pred, 'r--', 'LineWidth', 1);
title('GP Prediction vs Ground Truth');
legend('Ground Truth (Clean)', 'GP Prediction');
xlabel('Sample Index'); ylabel('Time to Phase Change [ds]');
grid on;

% Plot 2: Prediction uncertainty vs staleness
subplot(1,2,2);
dt_valid = delta_t(valid_idx);
scatter(dt_valid, y_sd, 10, 'filled', 'MarkerFaceAlpha', 0.3);
xlabel('delta\_t (seconds since last valid)');
ylabel('GP Prediction Std Dev (ysd)');
title('Uncertainty vs Data Staleness');
grid on;

% Report ARD kernel length scales (feature importance)
fprintf('\n--- ARD Kernel Length Scales (lower = more important) ---\n');
sigmaL = gprMdl.KernelInformation.KernelParameters(1:end-1);
for i = 1:length(feature_names)
    fprintf('  %-12s: %.3f\n', feature_names{i}, sigmaL(i));
end
