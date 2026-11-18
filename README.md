# README

## Overview

This repository contains MATLAB scripts for the parameter estimation, 
validation, and dosing analysis of an ordinary differential equation (ODE)-based 
mathematical model of Chemical Self-Assembling Nanorings (CSAN)-mediated 
tumor killing by T cells. CSANs are T cell engager (TCE) therapeutics that 
can bind to both tumor cells and T cells, promoting cellular engagement and 
tumor killing. This repository accompanies the associated publication, where 
full biological and mathematical details are provided.

The scripts are intended for mathematical biologists interested in applying 
ODE-based modeling frameworks to T cell engager therapies. The workflow 
proceeds from an initial complex model formulation through to a simplified 
nondimensionalized model, leave-one-out cross-validation, and CSAN dosing 
analysis across multiple donor-specific parameter sets.

---

## Repository Contents

### 1. `Complex_Model_Fitting_Final.m`
Performs multistart constrained optimization (`fmincon`, SQP algorithm) to 
estimate parameters of the full Complex Model — a detailed 9-state ODE system 
describing CSAN-mediated tumor killing by T cells. This model explicitly tracks 
multiple CSAN-binding pathways and three distinct trimer complex formation routes. 
This script represents the initial model development stage. The Complex Model 
was subsequently simplified to address parameter identifiability issues; see the 
associated publication for details.

**Outputs:**
- `Complex_Model_Estimates.csv` — Parameter estimates from all random starts
- `Complex_Model_Estimate_Errors.csv` — Cost function values from all random starts
- `Complex_Model_Parameters.txt` — Best-fit parameter values and final error

---

### 2. `CSAN_Parameter_Fitting.m`
Performs multistart constrained optimization to estimate parameters of the 
simplified nondimensionalized ODE model. Following parameter estimation, this 
script carries out:
- **Profile likelihood analysis** for parameter identifiability assessment
- **Local sensitivity analysis** using forward finite differences
- **Global sensitivity analysis** using Sobol indices

This script represents the finalized modeling approach used in the associated 
publication.

**Outputs:**
- `All_param_estimates_D41.csv` — Parameter estimates from all random starts
- `All_errors_D41.csv` — Cost function values from all random starts
- `Sensitivity_Analysis_D41.csv` — Local sensitivity analysis results
- `Simplified_Fit_Parameters_D41.txt` — Best-fit parameter values and final error
- `Simplified_Fit_D41_A431R.png` — Plot of model fit vs experimental data

---

### 3. `CSAN_Parameter_Fitting_LOO_Optimized.m`
Performs Leave-One-Dose-Out (LOO) cross-validation for the simplified 
nondimensionalized ODE model. For each experimental dose, the model is fit 
to the remaining doses and the resulting parameters are used to predict the 
held-out dose. A ratio metric (R_i) comparing prediction error to training 
error is computed as a generalization diagnostic.

**Outputs:**
- `LOO_Errors_D41.csv` — Prediction error for each left-out dose
- `LOO_TrainingErrors_D41.csv` — Training error for each LOO fold
- `LOO_RatioMetric_D41.csv` — Ratio of prediction to training error (R_i)

---

### 4. `CSAN_Dosing_Heatmap.m`
Uses donor-specific best-fit parameter sets (estimated via 
`CSAN_Parameter_Fitting.m`) from five donors to generate heatmaps 
investigating the minimum CSAN dose required to reduce normalized tumor 
burden below 50% of its initial size within a 24-hour simulation window. 
Heatmaps are produced as a function of CSAN construct properties — the Hill 
coefficient (n_T) and the dissociation constant (k_D) — allowing exploration 
of how construct design affects therapeutic efficacy across donors. Gray cells 
indicate that no dose within the explored candidate range satisfied the 
threshold, given the arbitrary 24-hour time frame and 50% burden threshold.

**Outputs:**
- Heatmap figure (displayed interactively; save manually if needed)

---

## Requirements

- **MATLAB R2025a**
- **Optimization Toolbox** — required by all scripts (fmincon)
- **Parallel Computing Toolbox** — required by `Complex_Model_Fitting_Final.m` 
  (optional; see note below), `CSAN_Parameter_Fitting.m`, and 
  `CSAN_Parameter_Fitting_LOO_Optimized.m`
- **Statistics and Machine Learning Toolbox** — required by 
  `CSAN_Parameter_Fitting.m` (Sobol sensitivity analysis via `sobolset`)

> **Note on Parallel Computing Toolbox:** Scripts that use `parpool` and 
> `parfor` will run correctly without the Parallel Computing Toolbox by 
> replacing `parpool` calls with nothing and replacing `parfor` with `for`. 
> The scripts will produce identical results but will run more slowly.

---

## Data

The experimental data files required to run these scripts are not included 
in this repository. Data will be made available upon reasonable request from 
the corresponding authors (see the associated publication for contact details).

### Expected Data Format

All scripts expect a CSV file (e.g. `D41 (A431R) 48hrs Raw Data.csv`) with 
the following structure:

- **Column 1:** Time points in hours (rows 2–7 are used; row 1 is a header)
- **Columns 8, 9, 10:** Triplicates for dose 1
- **Columns 11, 12, 13:** Triplicates for dose 2
- **...and so on**, with 3 columns per dose condition

Each replicate is normalized to its first time point internally by the 
scripts before fitting or analysis. 

> **Note:** Some donor datasets may contain only two replicates rather than 
> three. The exemplary script assumes three replicates per dose. If adapting these 
> scripts to datasets with a different number of replicates, the column 
> indexing and cost function normalization should be updated accordingly.

---

## License

This repository is made available for academic and research purposes in 
conjunction with the associated publication. Please cite the associated 
publication if you use or adapt these scripts in your own work.
