% =========================================================================
% CSAN_Dosing_Heatmap
%
% Generates heatmaps to investigate the minimum CSAN dose required to
% reduce normalized tumor burden below a specified threshold, as a function
% of CSAN construct properties (Hill coefficient nT and dissociation
% constant kD), for five donor-specific parameter sets.
%
% For each donor, the ODE model is simulated over a 24-hour window (an
% arbitrary exemplary time frame) across a grid of (nT, kD) values. At
% each grid point, the minimum CSAN dose from a candidate set that drives
% normalized tumor burden below the threshold is recorded.
%
% Gray cells indicate that no dose within the explored candidate range
% was sufficient to reduce tumor burden below the threshold (50% of
% initial size at 24 hours). This reflects the arbitrary nature of the
% threshold and time frame, not a fundamental model limitation.
%
% The white horizontal line in each panel marks the experimentally
% measured kD value for the CSAN construct used with that donor.
%
% Donor-specific parameters (kD, E0_dim, T0_dim) reflect individual
% experiment specifications and were determined experimentally.
%
% Note: CSAN concentration is held constant throughout the simulation
% (consistent with the nondimensionalization approach used across all
% scripts in this repository — see associated publication for details).
%
% Requirements:
%   - MATLAB ODE solver (ode15s)
% =========================================================================

clc; clear; close all;

%% ---------------- Donor Parameter Sets ----------------
% Each donor's parameter vector: [a, kD, T_max, rC, nT, bind, prolif, E0_dim, T0_dim]
%
%   a       - Tumor population growth rate (1/hr)
%   kD      - CSAN dissociation constant for binding to tumor cells (nM)
%             (donor- and experiment-specific)
%   T_max   - Maximum rate of tumor cell transition to CSAN-bound state
%   rC      - T cell killing and recycling rate from trimer complex
%   nT      - Hill coefficient for CSAN-bound tumor cell transition function
%   bind    - Binding rate of T cells to CSAN-bound tumor cells
%   prolif  - T cell proliferation/stimulation rate from trimer complex signals
%   E0_dim  - Initial T cell count (donor- and experiment-specific)
%   T0_dim  - Initial tumor cell count (donor- and experiment-specific)
%
% Note: CSAN dose (C0_dim) is not included here — it is swept separately
% over C0_candidates and appended at runtime (see heatmap loop below).

donors = {
    'D32', [0.0301, 60,  20, 0.030439, 6.3703, 9.4899e-6, 0.50557, 30000, 10000];
    'D41', [0.0236, 60,  20, 0.045478, 5.2191, 9.831e-6,  0.55559, 30000, 10000];
    'D42', [0.0422, 60,  20, 0.046888, 5.7418, 2.3217e-5, 0.5203,  30000, 10000];
    'D31', [0.0225, 120, 20, 0.048627, 2.5674, 6.4372e-6, 0.91919, 50000, 10000];
    'D35', [0.0264, 120, 20, 0.032019, 2.6269, 5.0321e-5, 0.73885, 50000, 10000];
};

%% ---------------- Sweep Parameters ----------------
nT_vals = linspace(2,   8,   40);  % Hill coefficient grid (x-axis)
kD_vals = linspace(20,  500, 50);  % Dissociation constant grid, nM (y-axis)

% Candidate CSAN doses to search over (nM)
% The minimum dose that drives tumor burden below threshold is recorded.
C0_candidates = linspace(1, 100, 40);

%% ---------------- Threshold ----------------
% Normalized tumor burden threshold at 24 hours.
% Gray cells indicate no candidate dose satisfied this threshold.
% Both the threshold and the 24-hour time frame are arbitrary design
% choices used as an illustrative example.
threshold = 0.50;

%% ---------------- Generate Heatmaps ----------------
figure;
t_layout = tiledlayout(2, 3);
colormap(parula);

for d = 1:size(donors, 1)

    name        = donors{d, 1};
    base_params = donors{d, 2};

    heatmap_data = NaN(length(kD_vals), length(nT_vals));

    for i = 1:length(nT_vals)
        for j = 1:length(kD_vals)

            % Update nT and kD for this grid point
            p      = base_params;
            p(5)   = nT_vals(i);   % nT
            p(2)   = kD_vals(j);   % kD

            % Search for minimum CSAN dose that drives tumor below threshold
            % C0_dim is appended here rather than stored in the donor vector,
            % since it is the variable being swept.
            required_C0 = NaN;
            for C0_test = C0_candidates
                p_full     = [p, C0_test];  % Append current dose
                tumor_val  = model_output_final_tumor_size(p_full);
                if ~isnan(tumor_val) && tumor_val < threshold
                    required_C0 = C0_test;
                    break;
                end
            end

            heatmap_data(j, i) = required_C0;
        end
    end

    % Plot heatmap for this donor
    nexttile;
    h = imagesc(nT_vals, kD_vals, heatmap_data);

    % Gray cells indicate NaN — no candidate dose satisfied the threshold
    set(h,   'AlphaData', ~isnan(heatmap_data));
    set(gca, 'Color',     [0.5 0.5 0.5]);
    set(gca, 'YDir',      'normal');

    title(name, 'FontSize', 14, 'FontWeight', 'bold');

    cb              = colorbar;
    cb.Label.String = 'Minimum CSAN Dose (nM)';

    % White horizontal line marks the experimentally measured kD value
    % for the CSAN construct used with this donor
    hold on;
    if d <= 3
        yline(60,  'w-', 'LineWidth', 2);   % Donors D32, D41, D42: kD = 60 nM
    else
        yline(120, 'w-', 'LineWidth', 2);   % Donors D31, D35:      kD = 120 nM
    end
    hold off;

end

% Shared axis labels
xlabel(t_layout, 'n_T',  'FontSize', 18, 'FontWeight', 'bold');
ylabel(t_layout, 'k_D',  'FontSize', 18, 'FontWeight', 'bold');


%% =========================================================================
% MODEL OUTPUT: model_output_final_tumor_size
%
% Simulates the nondimensionalized ODE model for a given parameter set
% and returns the normalized total tumor burden at the end of the
% simulation window.
%
% Input:
%   x - Parameter vector [a, kD, T_max, rC, nT, bind, prolif, E0_dim,
%                         T0_dim, C0_dim]
%
% Output:
%   output - Normalized total tumor burden at final time point
%            (NaN if ODE integration fails)
% =========================================================================
function output = model_output_final_tumor_size(x)

a      = x(1);
kD     = x(2);
T_max  = x(3);
rC     = x(4);
nT     = x(5);
bind   = x(6);
prolif = x(7);
E0_dim = x(8);
T0_dim = x(9);
C0_dim = x(10);

% Nondimensionalized initial conditions: [T, Tb, E, Tr]
% Note: CSAN concentration is held constant at its initial nondimensional
% value (C = 1) and substituted directly into zetaH_T. It is not tracked
% as a state variable, consistent with the approach used across all
% scripts in this repository.
y0    = [1.0, 0.0, 1.0, 0.0];
tspan = [0, 24];  % 24-hour simulation window (arbitrary exemplary time frame)

options = odeset('RelTol', 1e-8, 'AbsTol', 1e-10, 'NonNegative', 1:4);

try
    [~, Y] = ode15s(@(t,y) nondimensionalized_ODE(t, y, a, kD, T_max, rC, nT, ...
        bind, prolif, T0_dim, E0_dim, C0_dim), tspan, y0, options);

    Y_end  = Y(end, :);

    % Tumor population = free tumor + CSAN-bound tumor + trimer complex
    output = Y_end(1) + Y_end(2) + Y_end(4);
catch
    output = NaN;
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
%   a, kD, T_max         - Fixed biological constants
%   rC, nT, bind, prolif - Fitted parameters
%   T0_dim, E0_dim       - Initial dimensional cell counts
%   C0_dim               - Dimensional CSAN dose (nM)
% =========================================================================
function dYdt = nondimensionalized_ODE(t, Y, a, kD, T_max, rC, nT, bind, prolif, T0_dim, E0_dim, C0_dim)

x_ratio = E0_dim / T0_dim;  % Effector-to-target ratio

% Nondimensionalized rate expressions
zetaH_T = ((T_max / a) * (1^nT)) / (((kD / C0_dim)^nT) + (1^nT));  % CSAN-bound transition rate (C = 1)
beta_E  = (bind * E0_dim) / a;     % Nondimensionalized T cell binding rate
beta_T  = (bind * T0_dim) / a;     % Nondimensionalized tumor binding rate
prolifH = prolif / (a * x_ratio);  % Nondimensionalized T cell proliferation rate
rCH     = rC / (a * x_ratio);      % Nondimensionalized killing/recycling rate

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