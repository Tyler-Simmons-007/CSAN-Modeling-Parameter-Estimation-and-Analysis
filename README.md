# CSAN-Modeling-Parameter-Estimation-and-Analysis
Data file(s) and MATLAB code(s) for mathematical modeling of CSANs. Use to reproduce computational results reported in the manuscript.

CSV files contain raw fluorescence imaging data from experiments. These experiments measure the fluorescence of tumor cells growing under various conditions, namely a tumor-only control, tumor cells in the presence of T cells, and tumor cells in the presence of T cells accompanied by various concentrations of CSAN T cell engagers. Separate data files refer to the individual T cell donors.

There are two exemplary MATLAB codes for parameter fitting, using the donor-specific data files. The first is the procedural fitting for the full ODE model, prior to model reduction and simplification. This file denotes the full model as the "complex" model. The other parameter fitting file makes use of a reduced and simplified ODE. These simplifications are detailed in the manuscript. Estimate analyses are also computed following parameter estimation for the reduced ODE, though not necessarily used for conclusions. 

Additional MATLAB codes are provided for calibrated model analysis and system probing.
