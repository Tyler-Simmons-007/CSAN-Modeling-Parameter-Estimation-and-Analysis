function CSAN_Parameter_Fitting
% =========================================================================
% CSAN_Parameter_Fitting
%
% Performs multistart constrained optimization (fmincon, SQP) to estimate
% parameters of the nondimensionalized simplified ODE model of
% CSAN-mediated tumor killing by T cells.
%
% Following parameter estimation, this script also performs:
%   - Profile likelihood analysis for parameter identifiability
%   - Local sensitivity analysis (forward finite difference)
%   - Global sensitivity analysis (Sobol indices)
%
% NOTE: This is the simplified model used in the final analysis. The full
% Complex Model and its parameter estimation script are provided separately
% in this repository. For a full description of the simplification process,
% refer to the associated publication.
%
% Outputs (saved to script directory):
%   All_param_estimates_D41.csv          - Parameter estimates from all random starts
%   All_errors_D41.csv                   - Cost function values from all random starts
%   Sensitivity_Analysis_D41.csv         - Local sensitivity analysis results
%   Simplified_Fit_Parameters_D41.txt    - Best-fit parameter values and error
%   Simplified_Fit_D41_A431R.png         - Plot of model fit vs experimental data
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
%   - MATLAB Statistics and Machine Learning Toolbox (sobolset)
% =========================================================================

clc; clear; close all;

script_folder = fileparts(mfilename('fullpath'));
if isempty(script_folder)
    script_folder = pwd;
end

%% ---------------- Fixed Biological Constants ----------------
% These values were estimated from control experiments or determined via
% profile likelihood analysis prior to this fitting procedure.

a     = 0.0236;  % Tumor population growth rate in the presence of T cells (1/hr)
                 % (estimated from tumor/T cell control experiments)
kD    = 60;      % CSAN dissociation constant for binding to tumor cells (nM)
T_max = 20;      % Maximum rate of tumor cell transition to CSAN-bound state
                 % (determined from profile likelihood identifiability analysis)
lambda = 0.2;    % Regularization hyperparameter for T cell fold-change penalty
                 % (chosen empirically from prior parameter estimation attempts)

%% ---------------- Fitted Parameter Bounds ----------------
% x = [rC, nT, bind, prolif]
%
%   rC     - T cell killing rate and recycling rate from trimer complex
%   nT     - Hill coefficient for CSAN-bound tumor cell transition function
%   bind   - Binding rate of T cells to CSAN-bound tumor cells
%   prolif - T cell proliferation/stimulation rate from trimer complex signals

lb = [0.02, 1.0, 0.0,    0.1];
ub = [0.09, 8.0, 1e-4,   1.6];

param_names = {'rC', 'nT', 'bind', 'prolif'};

%% ---------------- Experimental Setup ----------------
% CSAN drug concentrations (nM)
z0_values = [400, 100, 25, 6.25, 1.56, 0.39];

% Initial cell population conditions (dimensional)
T0_dim = 10000;        % Initial tumor cell count
E0_dim = 3 * T0_dim;  % Initial T cell count (3:1 effector-to-target ratio)

% Load experimental data
% See header for expected CSV format.
% Note: raw data file is not included in this repository.
M = csvread('D41 (A431R) 48hrs Raw Data.csv');

%% ---------------- Multistart Optimization ----------------
% Parallelization is applied across random starts to speed up optimization.
% If the Parallel Computing Toolbox is unavailable, remove the parpool line
% and replace 'parfor' with 'for'.
if isempty(gcp('nocreate'))
    parpool;
end

num_guesses = 200;
nparams     = numel(lb);

x_best_all = nan(num_guesses, nparams);
f_best_all = nan(num_guesses, 1);

parfor k = 1:num_guesses
    try
        x0 = lb + (ub - lb) .* rand(1, nparams);
        options = optimoptions('fmincon', ...
            'Algorithm',              'sqp', ...
            'MaxIterations',          1000, ...
            'MaxFunctionEvaluations', 1e5, ...
            'TolCon',                 1e-8, ...
            'OptimalityTolerance',    1e-10, ...
            'StepTolerance',          1e-10, ...
            'Display',                'off');

        f = @(x) combined_csan_fit_dynamic(x, z0_values, M, a, kD, T_max, lambda);
        [x, err] = fmincon(f, x0, [], [], [], [], lb, ub, [], options);

        x_best_all(k, :) = x;
        f_best_all(k)    = err;
    catch ME
        fprintf('Skipping failed initial guess %d: %s\n', k, ME.message);
    end
end

% Select best parameter set from valid runs
valid_idx = ~isnan(f_best_all);
if ~any(valid_idx)
    error('All optimization runs failed. Check model and tolerances.');
end

[f_best_global, loc] = min(f_best_all(valid_idx));
x_candidates         = x_best_all(valid_idx, :);
x_best               = x_candidates(loc, :);

%% ---------------- Save Optimization Results ----------------
writematrix(x_best_all, fullfile(script_folder, 'All_param_estimates_D41.csv'));
writematrix(f_best_all, fullfile(script_folder, 'All_errors_D41.csv'));

fprintf('\nBest-fit parameters (error = %.8g):\n', f_best_global);
for i = 1:nparams
    fprintf('  %-10s  %.8g\n', param_names{i}, x_best(i));
end

% Write best-fit parameters to text file
fid = fopen(fullfile(script_folder, 'Simplified_Fit_Parameters_D41.txt'), 'w');
fprintf(fid, 'Simplified Model Fitted Parameters (D41):\n');
for i = 1:nparams
    fprintf(fid, '%s: %.8g\n', param_names{i}, x_best(i));
end
fprintf(fid, 'Error: %.8g\n', f_best_global);
fclose(fid);

%% ---------------- Profile Likelihood Analysis ----------------
% For each parameter, the remaining parameters are re-optimized while the
% profiled parameter is held fixed at a grid of values across its bounds.
% The resulting cost profile is used to visually assess identifiability.
%
% Note: a chi-squared threshold is not applied here. Because the cost
% function is normalized and nondimensionalized, the standard chi-squared
% critical value does not have a rigorous statistical justification in this
% context. Identifiability is assessed visually from the profile shape.

fprintf('\nStarting profile likelihood analysis...\n');

n_profile_points = 25;  % Number of fixed values per parameter
num_resamples    = 5;   % Number of random restarts per profile point

profile_results = cell(nparams, 1);

for param_idx = 1:nparams
    fprintf('Profiling parameter %d: %s\n', param_idx, param_names{param_idx});

    % Create fixed value grid, replacing nearest point with best-fit value
    fixed_param_vals = linspace(lb(param_idx), ub(param_idx), n_profile_points);
    [~, idx_closest] = min(abs(fixed_param_vals - x_best(param_idx)));
    fixed_param_vals(idx_closest) = x_best(param_idx);

    costs_tmp = nan(length(fixed_param_vals), 1);

    % Pre-generate initial guesses for all profile points
    % First guess is always the global best-fit; remainder are random
    all_initial_guesses = cell(length(fixed_param_vals), num_resamples);
    for j = 1:length(fixed_param_vals)
        all_initial_guesses{j, 1} = x_best;
        for g = 2:num_resamples
            all_initial_guesses{j, g} = lb + rand(1, nparams) .* (ub - lb);
        end
    end

    % Parallelization is applied over profile points here rather than over
    % random starts (as in the main optimization loop), since parfor cannot
    % be directly nested. This distributes the most computationally
    % expensive loop across workers.
    % If the Parallel Computing Toolbox is unavailable, replace 'parfor'
    % with 'for'.
    parfor j = 1:length(fixed_param_vals)
        fixed_val = fixed_param_vals(j);

        % Skip optimization at the best-fit point; cost is already known
        if abs(fixed_val - x_best(param_idx)) < 1e-12
            costs_tmp(j) = f_best_global;
            continue
        end

        cost_vals = nan(num_resamples, 1);

        for i = 1:num_resamples
            x0_prof = all_initial_guesses{j, i};
            x0_prof(param_idx) = [];

            lb_prof = lb; lb_prof(param_idx) = [];
            ub_prof = ub; ub_prof(param_idx) = [];

            f_profile = @(x_free) profile_cost(x_free, param_idx, fixed_val, ...
                z0_values, M, lb, ub, a, kD, T_max, lambda);

            try
                options = optimoptions('fmincon', ...
                    'Display',                'off', ...
                    'Algorithm',              'sqp', ...
                    'MaxIterations',          200, ...
                    'MaxFunctionEvaluations', 5000, ...
                    'TolX',                   1e-8, ...
                    'TolFun',                 1e-8, ...
                    'TolCon',                 1e-8);
                [~, cost_val] = fmincon(f_profile, x0_prof, [], [], [], [], lb_prof, ub_prof, [], options);
                cost_vals(i) = cost_val;
            catch
                cost_vals(i) = NaN;
            end
        end

        valid_costs = cost_vals(~isnan(cost_vals));
        if ~isempty(valid_costs)
            costs_tmp(j) = min(valid_costs);
        else
            costs_tmp(j) = NaN;
        end
    end

    profile_results{param_idx} = [fixed_param_vals(:), costs_tmp(:)];
end

% Plot profile likelihood results
figure;
for i = 1:nparams
    subplot(2, 2, i);
    result = profile_results{i};
    plot(result(:,1), result(:,2), 'b-o', 'LineWidth', 2);
    hold on;
    yline(f_best_global, 'r--', 'LineWidth', 1.5);
    title(['Profile: ', param_names{i}], 'Interpreter', 'none');
    xlabel('Fixed Parameter Value');
    ylabel('Cost');
    grid on;
end
sgtitle('Profile Likelihood Analysis');

%% ---------------- Local Sensitivity Analysis ----------------
% Forward finite difference approximation of the sensitivity of the cost
% function to each parameter at the best-fit point.

fprintf('\nPerforming local sensitivity analysis on best-fit parameters...\n');

epsilon            = 1e-4;  % Relative perturbation size
sensitivity_scores = zeros(1, nparams);
base_cost          = f_best_global;

for i = 1:nparams
    x_perturb    = x_best;
    delta        = epsilon * x_best(i);
    if delta == 0
        delta = epsilon;  % Avoid zero perturbation for parameters at zero
    end
    x_perturb(i) = x_best(i) + delta;

    try
        perturbed_cost        = combined_csan_fit_dynamic(x_perturb, z0_values, M, a, kD, T_max, lambda);
        sensitivity_scores(i) = abs((perturbed_cost - base_cost) / delta);
    catch
        sensitivity_scores(i) = NaN;
        warning('Sensitivity calculation failed for parameter %s', param_names{i});
    end
end

% Normalize scores relative to most sensitive parameter
normalized_scores = sensitivity_scores / max(sensitivity_scores);

fprintf('\nLocal Sensitivity Analysis (Forward Finite Difference):\n');
fprintf('%-10s  %-20s  %-20s\n', 'Parameter', 'Sensitivity', 'Normalized');
for i = 1:nparams
    fprintf('%-10s  %20.6e  %20.6f\n', param_names{i}, sensitivity_scores(i), normalized_scores(i));
end

% Save sensitivity results
sensitivity_table = table(param_names(:), sensitivity_scores(:), normalized_scores(:), ...
    'VariableNames', {'Parameter', 'Sensitivity', 'NormalizedSensitivity'});
writetable(sensitivity_table, fullfile(script_folder, 'Sensitivity_Analysis_D41.csv'));

% Plot normalized sensitivity
figure;
bar(normalized_scores, 'FaceColor', [0.1 0.5 0.1]);
xticks(1:nparams);
xticklabels(param_names);
xtickangle(45);
ylabel('Normalized Sensitivity');
title('Local Parameter Sensitivity (Forward Finite Difference)');
grid on;

%% ---------------- Global Sensitivity Analysis (Sobol) ----------------
% Sobol indices quantify the contribution of each parameter to the
% variance of the cost function output across the full parameter space.
% First-order indices measure individual parameter contributions;
% total-effect indices include interactions with other parameters.

fprintf('\nPerforming global Sobol sensitivity analysis...\n');

N = 1000;  % Number of Sobol samples
d = nparams;

[A, B, AB] = generate_sobol_samples(N, d, lb, ub);

YA  = nan(N, 1);
YB  = nan(N, 1);
YAB = nan(N, d);

% Evaluate model at base sample matrices A and B
% Parallelization is applied here rather than over random starts, since
% parfor cannot be directly nested. This distributes the most expensive
% loop across workers.
% If the Parallel Computing Toolbox is unavailable, replace 'parfor'
% with 'for'.
parfor i = 1:N
    YA(i) = combined_csan_fit_dynamic(A(i,:), z0_values, M, a, kD, T_max, lambda);
    YB(i) = combined_csan_fit_dynamic(B(i,:), z0_values, M, a, kD, T_max, lambda);
end

% Evaluate model at AB matrices (one per parameter)
for j = 1:d
    parfor i = 1:N
        YAB(i,j) = combined_csan_fit_dynamic(AB{j}(i,:), z0_values, M, a, kD, T_max, lambda);
    end
end

% Compute Sobol indices using Saltelli estimator
VY = var([YA; YB]);  % Total output variance
S  = zeros(d, 1);    % First-order indices
ST = zeros(d, 1);    % Total-effect indices

for i = 1:d
    S(i)  = mean(YB .* (YAB(:,i) - YA)) / VY;
    ST(i) = mean((YA - YAB(:,i)).^2) / (2 * VY);
end

% Plot Sobol indices
figure;
bar([S, ST]);
legend('First-order', 'Total-effect');
xticks(1:d);
xticklabels(param_names);
xtickangle(45);
ylabel('Sobol Index');
title('Global Sensitivity Analysis (Sobol Indices)');
grid on;

%% ---------------- Plot: Model Fit vs Data ----------------
colors = [
    0.0, 0.0, 0.0;
    0.3, 0.75, 1.0;
    0.5, 0.0, 0.5;
    1.0, 0.5, 0.0;
    0.0, 0.4, 0.0;
    0.0, 0.8, 0.0
];

% Extract best-fit parameters for plotting
rC     = x_best(1);
nT     = x_best(2);
bind   = x_best(3);
prolif = x_best(4);

% Nondimensionalized initial conditions
% Note: CSAN concentration (previously Y(4)) is held constant at its
% initial nondimensional value of 1 and substituted directly into the ODE.
% It is no longer tracked as a state variable.
x_init = [1, 0, 1, 0];  % [T, Tb, E, Tr]

figure;
hold on;
for i = 1:length(z0_values)
    z0 = z0_values(i);

    t_data      = M(2:7, 1);
    y_data1_raw = M(2:7, 8  + 3*(i-1));
    y_data2_raw = M(2:7, 9  + 3*(i-1));
    y_data3_raw = M(2:7, 10 + 3*(i-1));

    y_data1 = y_data1_raw / y_data1_raw(1);
    y_data2 = y_data2_raw / y_data2_raw(1);
    y_data3 = y_data3_raw / y_data3_raw(1);

    C0_dim = z0;

    options_ode = odeset('RelTol', 1e-8, 'AbsTol', 1e-10, 'NonNegative', 1:4);
    [time, x_sol] = ode15s(@(t,Y) nondimensionalized_ODE(t, Y, rC, nT, bind, prolif, ...
        T0_dim, E0_dim, C0_dim, a, kD, T_max), [4, 30], x_init, options_ode);

    current_color = colors(i, :);

    % Tumor population = free tumor + CSAN-bound tumor + trimer complex
    plot(time, x_sol(:,1) + x_sol(:,2) + x_sol(:,4), ...
        '-', 'LineWidth', 2.5, 'Color', current_color, ...
        'DisplayName', ['Fit: ', num2str(z0), ' nM']);
    plot(t_data, y_data1, 'o', 'MarkerSize', 10, ...
        'MarkerEdgeColor', current_color, 'MarkerFaceColor', current_color, ...
        'DisplayName', ['Rep 1: ', num2str(z0), ' nM']);
    plot(t_data, y_data2, 'o', 'MarkerSize', 10, ...
        'MarkerEdgeColor', current_color, 'MarkerFaceColor', current_color, ...
        'DisplayName', ['Rep 2: ', num2str(z0), ' nM']);
    plot(t_data, y_data3, 'o', 'MarkerSize', 10, ...
        'MarkerEdgeColor', current_color, 'MarkerFaceColor', current_color, ...
        'DisplayName', ['Rep 3: ', num2str(z0), ' nM']);
end

title('Simplified Model Fit: D41 (A431R)', 'FontSize', 20);
xlabel('Time (hours)', 'FontSize', 15);
ylabel('Normalized Tumor Population', 'FontSize', 15);
legend('Location', 'bestoutside');
grid on;
saveas(gcf, fullfile(script_folder, 'Simplified_Fit_D41_A431R.png'));

%% ---------------- Plot: State Variable Trajectories ----------------
% State variables:
%   Y(1) = T  : free tumor cell population (normalized)
%   Y(2) = Tb : CSAN-bound tumor cell population (normalized)
%   Y(3) = E  : T cell population (normalized)
%   Y(4) = Tr : trimer complex population (normalized)
%
% Note: CSAN concentration is held constant at 1 and is not plotted.

state_labels = {'T (Tumor)', 'Tb (CSAN-bound Tumor)', 'E (T cells)', 'Tr (Trimer)'};

figure;
for state_idx = 1:4
    subplot(2, 2, state_idx);
    hold on;

    for i = 1:length(z0_values)
        z0     = z0_values(i);
        C0_dim = z0;

        options_ode = odeset('RelTol', 1e-8, 'AbsTol', 1e-10, 'NonNegative', 1:4);
        [time, x_sol] = ode15s(@(t,Y) nondimensionalized_ODE(t, Y, rC, nT, bind, prolif, ...
            T0_dim, E0_dim, C0_dim, a, kD, T_max), [4, 30], x_init, options_ode);

        plot(time, x_sol(:, state_idx), 'LineWidth', 2, 'Color', colors(i,:), ...
            'DisplayName', ['z_0 = ', num2str(z0), ' nM']);
    end

    title(state_labels{state_idx}, 'FontSize', 14);
    xlabel('Time (hours)', 'FontSize', 12);
    ylabel('Normalized Population', 'FontSize', 12);
    legend('Location', 'best');
    grid on;
end

sgtitle('State Variable Trajectories', 'FontSize', 18);

%% ---------------- Cleanup ----------------
if ~isempty(gcp('nocreate'))
    delete(gcp('nocreate'));
end

end % end main function


%% =========================================================================
% COST FUNCTION: combined_csan_fit_dynamic
%
% Computes the sum of squared errors between ODE-simulated normalized tumor
% population and experimental triplicates across all doses.
% Includes a regularization penalty on T cell fold-change to enforce
% biologically plausible T cell dynamics.
%
% Inputs:
%   x              - Parameter vector [rC, nT, bind, prolif]
%   z0_values      - Drug dose concentrations (nM)
%   M              - Raw data matrix
%   a, kD, T_max,
%   lambda         - Fixed biological constants (see main header)
%
% Output:
%   cost - Sum of squared errors (scalar)
% =========================================================================
function cost = combined_csan_fit_dynamic(x, z0_values, M, a, kD, T_max, lambda)

cost = 0;

for i = 1:length(z0_values)
    try
        z0     = z0_values(i);
        t_data = M(2:7, 1);

        % Extract and normalize triplicates to first time point
        y_data1 = M(2:7, 8  + 3*(i-1)) / M(2, 8  + 3*(i-1));
        y_data2 = M(2:7, 9  + 3*(i-1)) / M(2, 9  + 3*(i-1));
        y_data3 = M(2:7, 10 + 3*(i-1)) / M(2, 10 + 3*(i-1));

        T0_dim = 10000;
        E0_dim = 3 * T0_dim;
        C0_dim = z0;
        x_init = [1, 0, 1, 0];

        rC     = x(1);
        nT     = x(2);
        bind   = x(3);
        prolif = x(4);

        options_ode = odeset('RelTol', 1e-8, 'AbsTol', 1e-10, 'NonNegative', 1:4);

        % Convert ODE warnings to errors to catch failed integrations cleanly
        warning('error', 'MATLAB:ode15s:IntegrationTolNotMet');
        warning('error', 'MATLAB:ode15s:IntegrationStepSizeTooSmall');

        [time, x_sol] = ode15s(@(t,Y) nondimensionalized_ODE(t, Y, rC, nT, bind, prolif, ...
            T0_dim, E0_dim, C0_dim, a, kD, T_max), t_data, x_init, options_ode);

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

end


%% =========================================================================
% PROFILE COST: profile_cost
%
% Wrapper around the main cost function for profile likelihood analysis.
% Holds one parameter fixed and optimizes over the remaining free parameters.
%
% Inputs:
%   x_free     - Free parameter vector (all parameters except fixed one)
%   param_idx  - Index of the fixed parameter
%   fixed_val  - Fixed value for the profiled parameter
%   z0_values  - Drug dose concentrations (nM)
%   M          - Raw data matrix
%   lb, ub     - Full parameter bounds (used for bounds checking)
%   a, kD,
%   T_max,
%   lambda     - Fixed biological constants (see main header)
%
% Output:
%   cost - Cost function value with fixed parameter substituted
% =========================================================================
function cost = profile_cost(x_free, param_idx, fixed_val, z0_values, M, lb, ub, a, kD, T_max, lambda)

x_full = zeros(1, length(lb));
x_full(param_idx) = fixed_val;

free_indices         = setdiff(1:length(lb), param_idx);
x_full(free_indices) = x_free;

% Enforce parameter bounds explicitly
if any(x_full < lb) || any(x_full > ub)
    cost = Inf; return;
end

cost = combined_csan_fit_dynamic(x_full, z0_values, M, a, kD, T_max, lambda);

end


%% =========================================================================
% SOBOL SAMPLE GENERATOR: generate_sobol_samples
%
% Generates quasi-random Sobol sample matrices A, B, and AB used for
% computing first-order and total-effect Sobol sensitivity indices.
%
% Inputs:
%   N    - Number of samples
%   d    - Number of parameters
%   lb   - Lower bounds for each parameter
%   ub   - Upper bounds for each parameter
%
% Outputs:
%   A    - Base sample matrix (N x d)
%   B    - Second sample matrix (N x d)
%   AB   - Cell array of d matrices, each (N x d), where column i of AB{i}
%          is taken from B and all other columns from A
% =========================================================================
function [A, B, AB] = generate_sobol_samples(N, d, lb, ub)

sobol   = sobolset(2*d, 'Skip', 1e3, 'Leap', 1e2);
samples = net(sobol, N);

A = samples(:, 1:d);
B = samples(:, d+1:end);

% Scale samples to parameter bounds
A = bsxfun(@plus, lb, bsxfun(@times, A, (ub - lb)));
B = bsxfun(@plus, lb, bsxfun(@times, B, (ub - lb)));

% Construct AB matrices for Saltelli estimator
AB = cell(d, 1);
for i = 1:d
    AB{i}        = A;
    AB{i}(:, i)  = B(:, i);
end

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
%   rC, nT, bind, prolif - Fitted parameters (see main header)
%   T0_dim, E0_dim       - Initial dimensional cell counts
%   C0_dim               - Dimensional drug dose (nM)
%   a, kD, T_max         - Fixed biological constants (see main header)
% =========================================================================
function dYdt = nondimensionalized_ODE(t, Y, rC, nT, bind, prolif, T0_dim, E0_dim, C0_dim, a, kD, T_max)

x_ratio = E0_dim / T0_dim;  % Effector-to-target ratio

% Nondimensionalized rate expressions
zetaH_T = ((T_max / a) * (1^nT)) / (((kD / C0_dim)^nT) + (1^nT));  % CSAN-bound transition rate (C = 1)
beta_E  = (bind * E0_dim) / a;    % Nondimensionalized T cell binding rate
beta_T  = (bind * T0_dim) / a;    % Nondimensionalized tumor binding rate
prolifH = prolif / (a * x_ratio); % Nondimensionalized T cell proliferation rate
rCH     = rC / (a * x_ratio);     % Nondimensionalized killing/recycling rate

dYdtau = zeros(4, 1);

% Y(1): Free tumor cells — grow, transition to CSAN-bound state
dYdtau(1) = (1 - zetaH_T) * Y(1);

% Y(2): CSAN-bound tumor cells — gain from transition, lost to trimer formation
dYdtau(2) = zetaH_T * Y(1) - beta_E * Y(2) * Y(3);

% Y(3): T cells — proliferate from trimer signals, lost to binding, recycled from trimer
dYdtau(3) = prolifH * Y(4) - beta_T * Y(2) * Y(3) + rCH * Y(4);

% Y(4): Trimer complexes — formed from T cell / CSAN-bound tumor binding, recycled
dYdtau(4) = beta_E * Y(2) * Y(3) - (x_ratio * rCH) * Y(4);

dYdt = a * dYdtau;

end