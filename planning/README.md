# Appendix B · Fixed-candidate trajectory selection

This module reproduces the exploratory two-aircraft simulation for AWESCO c0, including Table B.1. It uses the original 288-byte forecast packets and seed 11. The adaptive packet experiments in the main study have separate endpoints.

## Reproduction

From the release root, run the complete simulation with Python 3.12, NumPy and CPU PyTorch. The validation environment used NumPy 2.5.3 and PyTorch 2.14.1+cpu.

```bash
python planning/replay.py
```

The default input is `base/WindField_Code_Data_Results.zip`, the intact [v1.0.2 archive](https://github.com/Zex0623/fixed-budget-flow-coding/releases/tag/v1.0.2). Use `--archive` to specify another location for that same file. Use `--scratch` to set a working directory for extracted modules and input grids. No network access or training is required.

To recompute just the table and block intervals from the archived case records using NumPy alone, run

```bash
python planning/replay.py --summary-only
```

Both commands print JSON with mean regret, agreement counts, violation counts and paired block intervals. The full simulation additionally checks the initial and validation trials, forecast packet lengths, shared candidate sets, candidate identities, costs and per-case regrets.

## Data and model provenance

The base archive contains the simulation in `windlab/planning.py`, forecast model definitions, the AWESCO local manifest and processed input grids, the selected model, normalization and the validation selection record. Four additional frozen checkpoints in `models/` reproduce the remaining rows of Table B.1. The selected model is loaded directly from `study/20261123/model_awesco/model.pt` in the base archive.

| Table B.1 | Model key | Source |
|---|---|---|
| POD ridge | pod_ridge | models/pod_ridge.npz |
| ROI-POD ridge | roi_pod_ridge | models/roi_pod_ridge.npz |
| Sparse frozen advection | sparse_advection | models/sparse_advection.pt |
| Full model | sparse_forecast | models/sparse_forecast.pt |
| Selected model | sparse_no_physics | Base archive |

The full model includes the divergence penalty. Validation selected the configuration without that penalty. The table uses the original validation choice throughout. The control cost was evaluated after model selection.

The file `reference.json` contains the SHA-256 checksums of the base archive, simulator, data manifest and model checkpoints. It records the original sample indices, query seeds, validation count, initial outcomes, 120 case-level decisions and the paired contrasts. The case data include the predicted and reference candidate indices, costs, penalized regret and constraint-violation flags. Candidate controls and cost vectors are regenerated from the shared simulator and grid inputs.

## Evaluation

Six observations precede four future fields at one-second intervals. Window starts are four frames apart. Seven initial test queries used the geometric bank without starting-wind compensation. All seven lacked a feasible reference candidate. The subsequent protocol uses two locally observed wind vectors at the initial aircraft positions for drag compensation. It evaluates 12 evenly spaced validation windows and 24 evenly spaced test windows. The validation check concerns reference feasibility. The compensated bank admits a feasible sequence for each of these cases.

Each method selects one of 82 common control sequences from its decoded forecast. During the first second, the receiver holds the first decoded lead constant. The remaining seconds interpolate successive forecast fields. Reference evaluation uses the final observed field at the issue time and the four simulated future fields from the same data window. Regret is the chosen candidate's reference penalized cost minus the minimum reference penalized cost in that bank. The simulation evaluates fixed candidate choices within the AWESCO grid.

The paired comparison subtracts frozen-advection regret from the model's regret for each matched test query. Contiguous issue times are grouped by the integer part of issue time divided by block duration. The main 30-second comparison uses seven blocks. The sensitivity checks use 20 and 45 seconds. Each interval uses 5,000 whole-block bootstrap replicates with random seed 20261125. Unequal block sizes are retained when computing pooled means. The selected-minus-frozen difference at 30 seconds is 0.009635, with a descriptive 95% percentile interval of [−0.045128, 0.085687].
