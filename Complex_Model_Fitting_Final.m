function Complex_Model_Fitting_Final
% =========================================================================
% Complex_Model_Fitting_Final
%
% Performs multistart constrained optimization (fmincon, SQP) to estimate
% parameters of the Complex Model — a detailed ODE system describing
% CSAN-mediated tumor killing by T cells, accounting for multiple
% CSAN-binding pathways and trimer complex formation.
%
% NOTE: This is the full Complex Model used in the initial stages of model
% development. It was subsequently simplified to reduce parameter
% identifiability issues. The simplified model and its parameter estimation
% scripts are provided separately in this repository. For a full description
% of the simplification process, refer to the associated publication.
%
% Outputs (saved to script directory):
%   Complex_Model_Estimates.csv      - Parameter estimates from all random starts
%   Complex_Model_Estimate_Errors.csv - Cost function values from all random starts
%   Complex_Model_Parameters.txt     - Best-fit parameter values and error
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
% =========================================================================

clc; clear; close all;

script_folder = fileparts(mfilename('fullpath'));
if isempty(script_folder)
    script_folder = pwd;
end

%% ---------------- Fixed Biological Constants ----------------
% These values were estimated from control experiments prior to this
% fitting procedure.
%
% Note: alpha and beta here correspond to the full Complex Model.
% In the simplified model, different parameter names and values are used
% following model reduction. See the associated publication for details.

alpha = 0.0266;      % Tumor population growth rate (1/hr)
                     % (distinct from the simplified model growth rate,
                     % which incorporates T cell effects from control data)
delta = 0.12875049;  % T cell death/exhaustion rate (1/hr)
beta  = 1e-6;        % Binding rate of free T cells to free tumor cells,
                     % forming ET complexes (1/(cell·hr))
gamma = 7.8323135;   % Dissociation rate of ET complex, recycling both
                     % T cells and tumor cells (1/hr)

kD_T  = 60;          % CSAN dissociation constant for binding to tumor cells (nM)
kD_E  = 1000;        % CSAN dissociation constant for binding to T cells (nM)
                     % (determined experimentally)

%% ---------------- Fitted Parameter Bounds ----------------
% x = [beta1, beta2, beta3, rC, T_max, nT, E_max, nE, vT, vE, rho, r]
%
%   beta1 - Binding rate of CSAN-bound T cells (EC) with free tumor cells (T)
%   beta2 - Binding rate of free T cells (E) with CSAN-bound tumor cells (CT)
%   beta3 - Binding rate of CSAN-bound T cells (EC) with CSAN-bound tumor cells (CT)
%   rC    - Tumor cell killing and T cell recycling rate from trimer complexes
%   T_max - Maximum transition rate of tumor cells to CSAN-bound state
%   nT    - Hill coefficient for CSAN-bound tumor cell transition function
%   E_max - Maximum transition rate of T cells to CSAN-bound state
%   nE    - Hill coefficient for CSAN-bound T cell transition function
%   vT    - CSAN concentration uptake rate due to tumor cell binding
%   vE    - CSAN concentration uptake rate due to T cell binding
%   rho   - T cell proliferation rate from trimer complex signals
%   r     - Tumor cell killing rate within ET complex

lb = [1e-6, 1e-6, 1e-6, 1e-4, 0.1, 1.0, 0.1, 1.0, 0.0, 0.0, 0.0, 0.0];
ub = [1.0,  1.0,  1.0,  10.0, 50.0, 8.0, 50.0, 8.0, 5.0, 5.0, 2.0, 2.0];

param_names = {'beta1','beta2','beta3','rC','T_max','n_T','E_max','n_E','v_T','v_E','rho','r'};

%% ---------------- Experimental Setup ----------------
% CSAN drug concentrations (nM)
c0_values = [400, 100, 25, 6.25, 1.56, 0.39];

% Initial cell population conditions (dimensional)
T0_dim = 10000;        % Initial tumor cell count
E0_dim = 3 * T0_dim;  % Initial T cell count (3:1 effector-to-target ratio)

% Load experimental data
% See header for expected CSV format.
% Note: raw data file is not included in this repository.
M = csvread('D41 (A431R) 48hrs Raw Data.csv');

%% ---------------- Multistart Optimization ----------------
% Note: parallelization (parfor) was removed from this script due to
% instability with the ODE solver under parallel execution.
% The loop runs sequentially; increase num_guesses for more thorough search
% at the cost of computation time.

num_guesses = 200;
nparams     = numel(lb);

x_best_all = nan(num_guesses, nparams);
f_best_all = nan(num_guesses, 1);

for k = 1:num_guesses
    try
        fprintf('Multi-start %d/%d\n', k, num_guesses);
        x0 = lb + (ub - lb) .* rand(1, nparams);
        options = optimoptions('fmincon', ...
            'Algorithm',              'sqp', ...
            'MaxIterations',          1000, ...
            'MaxFunctionEvaluations', 1e5, ...
            'TolCon',                 1e-8, ...
            'OptimalityTolerance',    1e-10, ...
            'StepTolerance',          1e-10, ...
            'Display',                'off');

        f = @(x) combined_trimer_cost(x, c0_values, M, alpha, delta, beta, gamma, kD_T, kD_E);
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

%% ---------------- Save Results ----------------
writematrix(x_best_all, fullfile(script_folder, 'Complex_Model_Estimates.csv'));
writematrix(f_best_all, fullfile(script_folder, 'Complex_Model_Estimate_Errors.csv'));

fprintf('\nBest-fit parameters (error = %.8g):\n', f_best_global);
for i = 1:nparams
    fprintf('  %-12s  %.8g\n', param_names{i}, x_best(i));
end

% Write best-fit parameters to text file
fid = fopen(fullfile(script_folder, 'Complex_Model_Parameters.txt'), 'w');
fprintf(fid, 'Fitted parameters (Complex Model):\n');
for i = 1:nparams
    fprintf(fid, '%s: %.8g\n', param_names{i}, x_best(i));
end
fprintf(fid, 'Error: %.8g\n', f_best_global);
fclose(fid);

%% ---------------- ODE Simulations (solve once per dose) ----------------
% Solve the ODE for each dose using best-fit parameters and store solutions.
% These are reused in both the fit plot and state variable trajectory plot
% below, avoiding redundant computation.

colors = [
    0.0, 0.0, 0.0;
    0.3, 0.75, 1.0;
    0.5, 0.0, 0.5;
    1.0, 0.5, 0.0;
    0.0, 0.4, 0.0;
    0.0, 0.8, 0.0
];

t_data     = M(2:7, 1);
t_fine     = linspace(t_data(1), t_data(end), 200);  % Fine time grid for trajectory plots
n_doses    = length(c0_values);

% Storage for solutions on data time points and fine time grid
X_at_tdata = cell(n_doses, 1);  % Solutions interpolated to t_data
X_fine     = cell(n_doses, 1);  % Solutions on fine time grid

options_ode = odeset('RelTol', 1e-8, 'AbsTol', 1e-10, 'NonNegative', 1:9);

% Convert ODE integration warnings to errors so they can be caught cleanly.
% This prevents partial or failed integrations from silently producing
% invalid results. If these warnings appear frequently, check parameter
% bounds and ODE tolerances.
warning('error', 'MATLAB:ode15s:IntegrationTolNotMet');
warning('error', 'MATLAB:ode15s:IntegrationStepSizeTooSmall');

for i = 1:n_doses
    z0   = c0_values(i);
    init = [T0_dim, E0_dim, 0, 0, 0, 0, 0, 0, z0];

    % Solve on fine grid for trajectory plots
    try
        [time_fine, X_f] = ode15s(@(t,y) trimer_ODE(t, y, x_best, alpha, delta, beta, gamma, kD_T, kD_E), ...
            t_fine, init, options_ode);
        X_fine{i} = interp1(time_fine, X_f, t_fine, 'linear', 'extrap');
    catch
        warning('ODE integration failed for dose %g nM (fine grid).', z0);
        X_fine{i} = nan(length(t_fine), 9);
    end

    % Solve on data time points for fit plot
    try
        [time_data, X_d] = ode15s(@(t,y) trimer_ODE(t, y, x_best, alpha, delta, beta, gamma, kD_T, kD_E), ...
            t_data, init, options_ode);
        X_at_tdata{i} = interp1(time_data, X_d, t_data, 'linear', 'extrap');
    catch
        warning('ODE integration failed for dose %g nM (data grid).', z0);
        X_at_tdata{i} = nan(length(t_data), 9);
    end
end

%% ---------------- Plot: Model Fit vs Data ----------------
% Observable is the sum of all tumor-containing species:
% T + ET + CT + ECT1 + ECT2 + ECT3 (columns 1,3,4,6,7,8)

figure; hold on;
for i = 1:n_doses
    z0 = c0_values(i);

    % Extract and normalize experimental replicates
    y_data1 = M(2:7, 8  + 3*(i-1)) ./ M(2, 8  + 3*(i-1));
    y_data2 = M(2:7, 9  + 3*(i-1)) ./ M(2, 9  + 3*(i-1));
    y_data3 = M(2:7, 10 + 3*(i-1)) ./ M(2, 10 + 3*(i-1));

    % Compute normalized observable from stored solution
    X_d    = X_at_tdata{i};
    obs    = X_d(:,1) + X_d(:,3) + X_d(:,4) + X_d(:,6) + X_d(:,7) + X_d(:,8);
    obs_norm = obs ./ obs(1);

    plot(t_data, obs_norm,  '-', 'LineWidth', 2, 'Color', colors(i,:));
    plot(t_data, y_data1,   'o', 'MarkerFaceColor', colors(i,:), 'MarkerEdgeColor', colors(i,:));
    plot(t_data, y_data2,   's', 'MarkerFaceColor', colors(i,:), 'MarkerEdgeColor', colors(i,:));
    plot(t_data, y_data3,   'd', 'MarkerFaceColor', colors(i,:), 'MarkerEdgeColor', colors(i,:));
end
title('Complex Model Fit');
xlabel('Time (hours)');
ylabel('Normalized Tumor Population (T + ET + CT + ECT1 + ECT2 + ECT3)');
grid on;

%% ---------------- Plot: State Variable Trajectories ----------------
state_labels = {'T', 'E', 'ET', 'CT', 'EC', 'ECT1', 'ECT2', 'ECT3', 'C'};

figure;
for sidx = 1:9
    subplot(3, 3, sidx); hold on;
    for i = 1:n_doses
        X_f = X_fine{i};
        plot(t_fine, X_f(:, sidx), 'LineWidth', 1.5, 'Color', colors(i,:));
    end
    title(state_labels{sidx});
    xlabel('Time (hours)');
    ylabel('Count');
    grid on;
    if sidx == 1
        legend(arrayfun(@(z) sprintf('z_0 = %g nM', z), c0_values, 'UniformOutput', false), ...
            'Location', 'bestoutside');
    end
end
sgtitle('Complex Model State Variable Trajectories');

end % end main function


%% =========================================================================
% COST FUNCTION: combined_trimer_cost
%
% Computes the sum of squared errors between ODE-simulated normalized tumor
% population and experimental triplicates across all doses.
% Includes a regularization penalty on T cell fold-change to enforce
% biologically plausible T cell dynamics.
%
% The observable (normalized tumor population) is defined as the sum of all
% tumor-containing species: T + ET + CT + ECT1 + ECT2 + ECT3.
%
% Note: cost is not normalized by the number of data points. This is
% intentional and consistent with the optimization conventions used during
% Complex Model development.
%
% Inputs:
%   x                    - Parameter vector [beta1,...,r] (see main header)
%   z0_values            - Drug dose concentrations (nM)
%   M                    - Raw data matrix
%   alpha, delta, beta,
%   gamma, kD_T, kD_E    - Fixed biological constants (see main header)
%
% Output:
%   cost - Sum of squared errors (scalar)
% =========================================================================
function cost = combined_trimer_cost(x, z0_values, M, alpha, delta, beta, gamma, kD_T, kD_E)

cost = 0;

for i = 1:length(z0_values)
    try
        z0     = z0_values(i);
        t_data = M(2:7, 1);

        % Extract and normalize triplicates to first time point
        y1 = M(2:7, 8  + 3*(i-1)) ./ M(2, 8  + 3*(i-1));
        y2 = M(2:7, 9  + 3*(i-1)) ./ M(2, 9  + 3*(i-1));
        y3 = M(2:7, 10 + 3*(i-1)) ./ M(2, 10 + 3*(i-1));

        T0   = 10000;
        E0   = 3 * T0;
        init = [T0, E0, 0, 0, 0, 0, 0, 0, z0];

        options_ode = odeset('RelTol', 1e-8, 'AbsTol', 1e-10, 'NonNegative', 1:9);

        % Convert ODE warnings to errors to catch failed integrations cleanly
        warning('error', 'MATLAB:ode15s:IntegrationTolNotMet');
        warning('error', 'MATLAB:ode15s:IntegrationStepSizeTooSmall');

        [time, X] = ode15s(@(t,y) trimer_ODE(t, y, x, alpha, delta, beta, gamma, kD_T, kD_E), ...
            t_data, init, options_ode);

        if length(time) < length(t_data) || any(isnan(X(:))) || any(isinf(X(:)))
            cost = Inf; return;
        end

        X_interp = interp1(time, X, t_data, 'linear', 'extrap');
        if any(isnan(X_interp(:))) || any(isinf(X_interp(:)))
            cost = Inf; return;
        end

        % Normalized tumor observable: sum of all tumor-containing species
        obs      = X_interp(:,1) + X_interp(:,3) + X_interp(:,4) + X_interp(:,6) + X_interp(:,7) + X_interp(:,8);
        obs_norm = obs ./ obs(1);

        cost = cost + sum((obs_norm - y1).^2) ...
                    + sum((obs_norm - y2).^2) ...
                    + sum((obs_norm - y3).^2);

        % T cell fold-change regularization penalty
        % Encourages T cell count to expand 2-3 fold over the experiment,
        % consistent with observed biological behavior.
        E_initial   = X_interp(1, 2);
        E_final     = X_interp(end, 2);
        fold_change = E_final / (E_initial + eps);

        penalty = 0;
        if fold_change < 2
            penalty = (2 - fold_change)^2;
        elseif fold_change > 3
            penalty = (fold_change - 3)^2;
        end
        cost = cost + 0.2 * penalty;

    catch
        cost = Inf; return;
    end
end

end


%% =========================================================================
% ODE SYSTEM: trimer_ODE
%
% Full Complex Model ODE system describing CSAN-mediated tumor killing
% by T cells, including multiple CSAN-binding pathways and trimer complex
% formation via three routes.
%
% State variables:
%   Y(1) = T    : free tumor cells
%   Y(2) = E    : free T cells
%   Y(3) = ET   : T cell / tumor cell complex (unassisted binding)
%   Y(4) = CT   : CSAN-bound tumor cells
%   Y(5) = EC   : CSAN-bound T cells
%   Y(6) = ECT1 : trimer complex (formed via E binding to CT)
%   Y(7) = ECT2 : trimer complex (formed via EC binding to T)
%   Y(8) = ECT3 : trimer complex (formed via EC binding to CT)
%   Y(9) = C    : free CSAN concentration
%
% Observable (normalized tumor population):
%   T + ET + CT + ECT1 + ECT2 + ECT3  (all tumor-containing species)
%
% Parameters:
%   x            - Fitted parameter vector [beta1,...,r] (see main header)
%   alpha, delta,
%   beta, gamma  - Fixed biological constants (see main header)
%   kD_T, kD_E   - CSAN dissociation constants for tumor and T cells (nM)
% =========================================================================
function dYdt = trimer_ODE(~, Y, x, alpha, delta, beta, gamma, kD_T, kD_E)

T    = Y(1);
E    = Y(2);
ET   = Y(3);
CT   = Y(4);
EC   = Y(5);
ECT1 = Y(6);
ECT2 = Y(7);
ECT3 = Y(8);
C    = Y(9);

beta1 = x(1);
beta2 = x(2);
beta3 = x(3);
rC    = x(4);
T_max = x(5);
nT    = x(6);
E_max = x(7);
nE    = x(8);
vT    = x(9);
vE    = x(10);
rho   = x(11);
r     = x(12);

% CSAN-dependent transition rate functions (Hill-type)
zeta_T    = (T_max .* C.^nT) ./ (kD_T.^nT + C.^nT);  % Tumor cell transition rate
zeta_E    = (E_max .* C.^nE) ./ (kD_E.^nE + C.^nE);  % T cell transition rate
ECT_total = ET + ECT1 + ECT2 + ECT3;                  % Total trimer complex count

% ODEs
% T: free tumor cells
% Growth from free and CSAN-bound tumor; lost to CSAN binding, ET formation,
% ECT2 formation; recycled from ET dissociation
dTdt    = alpha .* (T + CT) - zeta_T .* T - beta .* E .* T - beta1 .* EC .* T + gamma .* ET;

% E: free T cells
% Proliferate from trimer signals; lost to CSAN binding, ET formation,
% ECT1 formation, death/exhaustion; recycled from ET dissociation and ECT1 killing
dEdt    = rho .* ECT_total - zeta_E .* E - beta .* E .* T - beta2 .* E .* CT ...
          - delta .* E + (gamma + r) .* ET + rC .* ECT1;

% ET: unassisted T cell / tumor cell complex
% Formed from free T and tumor binding; lost to dissociation and killing
dETdt   = beta .* E .* T - r .* ET - gamma .* ET;

% CT: CSAN-bound tumor cells
% Gained from tumor CSAN binding; lost to ECT1 and ECT3 formation
dCTdt   = zeta_T .* T - beta2 .* E .* CT - beta3 .* EC .* CT;

% EC: CSAN-bound T cells
% Gained from T cell CSAN binding; lost to ECT2 and ECT3 formation and death;
% recycled from ECT2 and ECT3 killing
dECdt   = zeta_E .* E - beta1 .* EC .* T - beta3 .* EC .* CT ...
          - delta .* EC + rC .* (ECT2 + ECT3);

% ECT1: trimer formed via E binding to CT
% Lost via killing/recycling
dECT1dt = beta2 .* E .* CT - rC .* ECT1;

% ECT2: trimer formed via EC binding to T
% Lost via killing/recycling
dECT2dt = beta1 .* EC .* T - rC .* ECT2;

% ECT3: trimer formed via EC binding to CT
% Lost via killing/recycling
dECT3dt = beta3 .* EC .* CT - rC .* ECT3;

% C: free CSAN concentration
% Lost due to binding to tumor cells and T cells;
% partially recovered from dead/recycled bound cells
dCdt    = - vT .* zeta_T .* T - vE .* zeta_E .* E ...
          + vT .* rC .* (ECT1 + ECT3) + vE .* delta .* EC;

dYdt = [dTdt; dEdt; dETdt; dCTdt; dECdt; dECT1dt; dECT2dt; dECT3dt; dCdt];

end