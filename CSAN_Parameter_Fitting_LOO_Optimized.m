function CSAN_Parameter_Fitting_LOO_Optimized
% =========================================================================
% CSAN_Parameter_Fitting_LOO_Optimized
%
% Performs Leave-One-Dose-Out (LOO) cross-validation for parameter
% estimation of a nondimensionalized ODE model of CSAN-mediated tumor
% cell killing by T cells.
%
% For each left-out dose, the model is fit to the remaining 5 doses via
% multistart constrained optimization (fmincon, SQP). The fitted parameters
% are then used to simulate the left-out dose and compute a prediction
% error. A ratio metric (R_i) compares LOO prediction error to training
% error as a generalization diagnostic.
%
% Outputs (saved to script directory):
%   LOO_Errors_D41.csv        - Prediction error for each left-out dose
%   LOO_TrainingErrors_D41.csv - Training error for each LOO fit
%   LOO_RatioMetric_D41.csv   - Ratio of prediction to training error (R_i)
%
% Data:
%   Requires 'D41 (A431R) 48hrs Raw Data.csv' (not included in repository).
%   The CSV is expected to have:
%     - Column 1: time points (rows 2-7 used)
%     - Columns 8,9,10: triplicates for dose 1
%     - Columns 11,12,13: triplicates for dose 2
%     - ... and so on for each dose (3 columns per dose)
%   Each replicate is normalized to its first time point before fitting.
%
% Requirements:
%   - MATLAB Optimization Toolbox (fmincon)
%   - MATLAB Parallel Computing Toolbox (parpool/parfor)
%     If Parallel Computing Toolbox is unavailable, replace 'parpool' and
%     'parfor' with a standard 'for' loop. The script will run correctly
%     but more slowly.
% =========================================================================

clc; clear; close all;

%% ---------------- Fixed Biological Constants ----------------
% These values were estimated from control data or determined via
% profile likelihood analysis prior to this fitting procedure.

a      = 0.0236;  % Intrinsic tumor population growth rate (1/hr)
kD     = 60;      % CSAN dissociation constant for binding to tumor cells (nM)
T_max  = 20;      % Maximum rate of tumor cell transition to CSAN-bound state
                  % (determined from profile likelihood identifiability analysis)
lambda = 0.2;     % Regularization hyperparameter for T cell fold-change penalty
                  % (chosen empirically from prior parameter estimation attempts)

%% ---------------- Setup ----------------
script_folder = fileparts(mfilename('fullpath'));

% Bounds for fitted parameters: [rC, nT, bind, prolif]
%   rC     - T cell killing rate and recycling rate from trimer complex
%   nT     - Hill coefficient for CSAN-bound tumor cell transition function
%   bind   - Binding rate of T cells to CSAN-bound tumor cells
%   prolif - T cell proliferation/stimulation rate from trimer complex signals
lb = [0.02, 1.0, 0.000001, 0.4];
ub = [0.06, 7.0, 0.0001,   1.2];

% Experimental drug doses (nM)
z0_values = [400, 100, 25, 6.25, 1.56, 0.39];

% Load experimental data
% See header for expected CSV format.
% Note: raw data file is not included in this repository.
M = csvread('D41 (A431R) 48hrs Raw Data.csv');

% Initial cell population conditions (dimensional)
T0_dim = 10000;        % Initial tumor cell count
E0_dim = 3 * T0_dim;  % Initial T cell count (3:1 effector-to-target ratio)

% Nondimensionalized initial conditions: [T, Tb, E, C, Tr]
% Y(1) = T  : tumor cell population (normalized)
% Y(2) = Tb : CSAN-bound tumor cell population (normalized)
% Y(3) = E  : T cell population (normalized)
% Y(4) = Tr : trimer complex population (normalized)
% Note: CSAN concentration (previously Y(4)) is held constant at its
% initial nondimensional value of 1 and has been substituted directly
% into the ODE. It is no longer tracked as a state variable.
x_init = [1, 0, 1, 0];

% Number of random initial guesses for multistart optimization
% Higher values increase the likelihood of finding the global minimum
% at the cost of computation time.
num_guesses = 200;

% Colors for subplot panels (one per dose)
colors = [
    1.0, 0.0, 0.0;
    1.0, 0.5, 0.0;
    0.0, 0.0, 0.5;
    0.3, 0.75, 1.0;
    0.0, 0.6, 0.0;
    1.00, 0.84, 0.00;
];

% Initialize output arrays
loo_errors       = nan(length(z0_values), 1);
E_train_minus_i  = nan(length(z0_values), 1);
R_i              = nan(length(z0_values), 1);

% Start parallel pool to accelerate multistart optimization.
% Parallelization is applied across the num_guesses random starts.
% If the Parallel Computing Toolbox is unavailable, remove this line
% and replace 'parfor' below with 'for'.
if isempty(gcp('nocreate'))
    parpool;
end

figure('Name', 'LOO Validation', 'NumberTitle', 'off');

%% ---------------- Leave-One-Dose-Out Loop ----------------
for left_out_idx = 1:length(z0_values)

    % Training set: all doses except the left-out one
    train_idx  = setdiff(1:length(z0_values), left_out_idx);
    z0_train   = z0_values(train_idx);

    %% --- Multistart Optimization on Training Set ---
    x_best_all_train = nan(num_guesses, 4);
    f_best_all_train = nan(num_guesses, 1);

    parfor k = 1:num_guesses
        try
            x0 = lb + (ub - lb) .* rand(1, 4);
            options = optimoptions('fmincon', ...
                'Algorithm',              'sqp', ...
                'MaxIterations',          1000, ...
                'MaxFunctionEvaluations', 1e5, ...
                'TolCon',                 1e-8, ...
                'OptimalityTolerance',    1e-10, ...
                'StepTolerance',          1e-10, ...
                'Display',                'off');

            f_train = @(x) combined_csan_fit_dynamic_normalized(x, z0_train, M, a, kD, T_max, lambda);
            [x, err] = fmincon(f_train, x0, [], [], [], [], lb, ub, [], options);

            x_best_all_train(k, :) = x;
            f_best_all_train(k)    = err;
        catch
            % Skip failed random starts (e.g. ODE integration failures)
        end
    end

    % Select best parameter set from valid runs
    valid_train      = ~isnan(f_best_all_train);
    [~, loc_train]   = min(f_best_all_train(valid_train));
    x_valid          = x_best_all_train(valid_train, :);
    x_best_train     = x_valid(loc_train, :);

    % Save training error for this LOO fold
    E_train_minus_i(left_out_idx) = min(f_best_all_train(valid_train));

    %% --- Validation on Left-Out Dose ---
    z0_val     = z0_values(left_out_idx);
    t_data     = M(2:7, 1);

    % Extract and normalize triplicates for the left-out dose
    y_data1_raw = M(2:7, 8 + 3*(left_out_idx - 1));
    y_data2_raw = M(2:7, 9 + 3*(left_out_idx - 1));
    y_data3_raw = M(2:7, 10 + 3*(left_out_idx - 1));

    y_data1 = y_data1_raw / y_data1_raw(1);
    y_data2 = y_data2_raw / y_data2_raw(1);
    y_data3 = y_data3_raw / y_data3_raw(1);

    % Simulate ODE with training-fitted parameters at the left-out dose
    options_ode = odeset('RelTol', 1e-8, 'AbsTol', 1e-10, 'NonNegative', 1:4);
    [time, x_sol] = ode15s(@(t, Y) nondimensionalized_ODE(t, Y, ...
        x_best_train(1), x_best_train(2), x_best_train(3), x_best_train(4), ...
        T0_dim, E0_dim, z0_val, a, kD, T_max), ...
        t_data, x_init, options_ode);

    x_sol_interp = interp1(time, x_sol, t_data, 'linear', 'extrap');

    % Compute normalized LOO prediction error (mean squared error per point)
    % Tumor population is the sum of free tumor (Y1), CSAN-bound tumor (Y2),
    % and trimer complex (Y4) compartments.
    n_points = numel(t_data) * 3;
    dataset_cost1 = sum((x_sol_interp(:,1) + x_sol_interp(:,2) + x_sol_interp(:,4) - y_data1(:)).^2);
    dataset_cost2 = sum((x_sol_interp(:,1) + x_sol_interp(:,2) + x_sol_interp(:,4) - y_data2(:)).^2);
    dataset_cost3 = sum((x_sol_interp(:,1) + x_sol_interp(:,2) + x_sol_interp(:,4) - y_data3(:)).^2);

    loo_errors(left_out_idx) = (dataset_cost1 + dataset_cost2 + dataset_cost3) / n_points;

    % Ratio metric: LOO prediction error relative to training error
    % R_i >> 1 suggests the model struggles to generalize to this dose
    R_i(left_out_idx) = loo_errors(left_out_idx) / E_train_minus_i(left_out_idx);

    %% --- Plot ---
    subplot(2, 3, left_out_idx); hold on;
    plot(t_data, y_data1, 'o', 'MarkerSize', 8, ...
        'MarkerEdgeColor', colors(left_out_idx,:), 'MarkerFaceColor', colors(left_out_idx,:));
    plot(t_data, y_data2, 'o', 'MarkerSize', 8, ...
        'MarkerEdgeColor', colors(left_out_idx,:), 'MarkerFaceColor', colors(left_out_idx,:));
    plot(t_data, y_data3, 'o', 'MarkerSize', 8, ...
        'MarkerEdgeColor', colors(left_out_idx,:), 'MarkerFaceColor', colors(left_out_idx,:));
    plot(t_data, x_sol_interp(:,1) + x_sol_interp(:,2) + x_sol_interp(:,4), ...
        '-', 'LineWidth', 2, 'Color', colors(left_out_idx,:));
    title(['Dose = ', num2str(z0_val), ' nM']);
    grid on;
end

% Shared axis labels for all subplots
han = axes(gcf, 'visible', 'off');
han.XLabel.Visible = 'on';
han.YLabel.Visible = 'on';
xlabel(han, 'Time (hours)', 'FontSize', 16);
ylabel(han, 'Normalized Tumor Population', 'FontSize', 16);

%% ---------------- Save Output Metrics ----------------
writematrix(loo_errors,      fullfile(script_folder, 'LOO_Errors_D41.csv'));
writematrix(E_train_minus_i, fullfile(script_folder, 'LOO_TrainingErrors_D41.csv'));
writematrix(R_i,             fullfile(script_folder, 'LOO_RatioMetric_D41.csv'));

fprintf('LOO fitting and validation completed.\n');
fprintf('LOO prediction errors:\n');   disp(loo_errors);
fprintf('LOO training errors:\n');     disp(E_train_minus_i);
fprintf('Ratio metric R_i:\n');        disp(R_i);

%% ---------------- Cleanup ----------------
if ~isempty(gcp('nocreate'))
    delete(gcp('nocreate'));
end

end % end main function


%% =========================================================================
% COST FUNCTION: combined_csan_fit_dynamic_normalized
%
% Computes the normalized mean squared error between ODE-simulated tumor
% populations and experimental triplicates across all training doses.
% Includes a regularization penalty on T cell fold-change to enforce
% biologically plausible T cell dynamics.
%
% Inputs:
%   x         - Parameter vector [rC, nT, bind, prolif]
%   z0_values - Training dose concentrations (nM)
%   M         - Raw data matrix
%   a, kD, T_max, lambda - Fixed biological constants (see header)
%
% Output:
%   cost - Normalized mean squared error (scalar)
% =========================================================================
function cost = combined_csan_fit_dynamic_normalized(x, z0_values, M, a, kD, T_max, lambda)

cost           = 0;
n_points_total = 0;

for i = 1:length(z0_values)
    try
        z0     = z0_values(i);
        t_data = M(2:7, 1);

        % Extract and normalize triplicates to first time point
        y_data1 = M(2:7, 8 + 3*(i-1)) / M(2, 8 + 3*(i-1));
        y_data2 = M(2:7, 9 + 3*(i-1)) / M(2, 9 + 3*(i-1));
        y_data3 = M(2:7, 10 + 3*(i-1)) / M(2, 10 + 3*(i-1));

        n_points_total = n_points_total + numel(t_data) * 3;

        T0_dim = 10000;
        E0_dim = 3 * T0_dim;
        x_init = [1, 0, 1, 0];

        rC = x(1); nT = x(2); bind = x(3); prolif = x(4);

        options_ode = odeset('RelTol', 1e-8, 'AbsTol', 1e-10, 'NonNegative', 1:4);
        warning('error', 'MATLAB:ode15s:IntegrationTolNotMet');
        warning('error', 'MATLAB:ode15s:IntegrationStepSizeTooSmall');

        [time, x_sol] = ode15s(@(t,Y) nondimensionalized_ODE(t, Y, rC, nT, bind, prolif, ...
            T0_dim, E0_dim, z0, a, kD, T_max), t_data, x_init, options_ode);

        if length(time) < length(t_data) || any(isnan(x_sol(:))) || any(isinf(x_sol(:)))
            cost = Inf; return;
        end

        x_sol_interp = interp1(time, x_sol, t_data, 'linear', 'extrap');
        if any(isnan(x_sol_interp(:))) || any(isinf(x_sol_interp(:)))
            cost = Inf; return;
        end

        % Tumor population = free tumor + CSAN-bound tumor + trimer complex
        dataset_cost1 = sum((x_sol_interp(:,1) + x_sol_interp(:,2) + x_sol_interp(:,4) - y_data1(:)).^2);
        dataset_cost2 = sum((x_sol_interp(:,1) + x_sol_interp(:,2) + x_sol_interp(:,4) - y_data2(:)).^2);
        dataset_cost3 = sum((x_sol_interp(:,1) + x_sol_interp(:,2) + x_sol_interp(:,4) - y_data3(:)).^2);
        cost = cost + dataset_cost1 + dataset_cost2 + dataset_cost3;

        % T cell fold-change regularization penalty
        % Encourages T cell count to expand 2-3 fold over the experiment,
        % consistent with observed biological behavior.
        Tcell_initial = x_sol_interp(1, 3);
        Tcell_final   = x_sol_interp(end, 3);
        fold_change   = Tcell_final / (Tcell_initial + eps);

        penalty = 0;
        if fold_change < 2
            penalty = (2 - fold_change)^2;
        elseif fold_change > 3
            penalty = (fold_change - 3)^2;
        end

        cost = cost + lambda * penalty;

    catch
        cost = Inf; return;
    end
end

% Normalize by total number of data points
cost = cost / n_points_total;

end


%% =========================================================================
% ODE SYSTEM: nondimensionalized_ODE
%
% Nondimensionalized ODE model of CSAN-mediated tumor killing by T cells.
%
% State variables:
%   Y(1) = T  : free tumor cell population (normalized)
%   Y(2) = Tb : CSAN-bound tumor cell population (normalized)
%   Y(3) = E  : T cell population (normalized)
%   Y(4) = Tr : trimer complex population (normalized)
%
% Note: CSAN concentration is held constant at its initial nondimensional
% value (C = 1) and substituted directly into zetaH_T. It is not tracked
% as a state variable.
%
% Parameters:
%   rC, nT, bind, prolif - Fitted parameters (see header)
%   T0_dim, E0_dim       - Initial dimensional cell counts
%   C0_dim               - Dimensional drug dose (nM)
%   a, kD, T_max         - Fixed biological constants (see header)
% =========================================================================
function dYdt = nondimensionalized_ODE(t, Y, rC, nT, bind, prolif, T0_dim, E0_dim, C0_dim, a, kD, T_max)

x_ratio = E0_dim / T0_dim;  % Effector-to-target ratio

% Nondimensionalized rate expressions
zetaH_T  = ((T_max / a) * (1^nT)) / (((kD / C0_dim)^nT) + (1^nT));  % CSAN-bound transition rate (C=1)
beta_E   = (bind * E0_dim) / a;   % Nondimensionalized T cell binding rate
beta_T   = (bind * T0_dim) / a;   % Nondimensionalized tumor binding rate
prolifH  = prolif / (a * x_ratio); % Nondimensionalized T cell proliferation rate
rCH      = rC / (a * x_ratio);     % Nondimensionalized killing/recycling rate

dYdtau = zeros(4, 1);

% Y(1): Free tumor cells — grow logistically, transition to CSAN-bound state
dYdtau(1) = (1 - zetaH_T) * Y(1);

% Y(2): CSAN-bound tumor cells — gain from transition, lost to trimer formation
dYdtau(2) = zetaH_T * Y(1) - beta_E * Y(2) * Y(3);

% Y(3): T cells — proliferate from trimer signals, lost to binding, recycled from trimer
dYdtau(3) = prolifH * Y(4) - beta_T * Y(2) * Y(3) + rCH * Y(4);

% Y(4): Trimer complexes — formed from T cell / CSAN-bound tumor binding, recycled
dYdtau(4) = beta_E * Y(2) * Y(3) - (x_ratio * rCH) * Y(4);

dYdt = a * dYdtau;

end