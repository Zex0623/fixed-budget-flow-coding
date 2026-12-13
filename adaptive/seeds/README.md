# Sensitivity to the training seed

The three existing particle image velocimetry checkpoints from v1.0.2 (seeds 11, 29 and 47) are applied to the same windows in five external cohorts. The original checkpoint choice used the validation criterion. The comparison adds no fitting, selection or tuning on these cohorts. Each transfer retains the archived normalization and changes only the spacing and time step passed to the transport operator. Fixed-prefix (m4), adaptive-prefix (adaptive) and enumerative-prefix (enum) packets all have 288 bytes.

Place this directory under the extension alongside codec/, fresh/ and results/. Run the main extension and its enumerative variant first. If this directory resides elsewhere, pass the extension path using --extension and the Poseidon file using --fresh.

```bash
python seeds/run_seeds.py WindField_Code_Data_Results.zip --piv <path-to-re242-and-re650-files> --other <path-to-Airfoil2D-and-shear-files>
```

The run verifies archived model and input hashes, checks that all three fits share the normalization and spatial weight array and regenerates all forecasts from the six observed frames. The first seed is checked against existing full and static Poseidon forecast arrays before coding. At inference the static control turns off the neural correction in each existing checkpoint, retaining the fitted spectral weights. It does not retrain a model. Raw predictions and the three actual serialized methods are evaluated on both settings.

- `seed_windows.csv.gz` contains per-window squared errors. For a fixed flow, window, seed and predictor, every packet represents the same input forecast. In each case the comparator for the weighted and unweighted coding errors is this forecast. The comparator for velocity, centroid displacement and centroid position is the measured or simulated future field.
- `seed_summary.csv` reports the root of the pooled mean squared error for each flow, predictor, seed and coding arm. Raw forecasts use a budget marker of zero. Cylinder and airfoil velocities are in mm/s, distances in mm. For shear, NS-BB and NS-SVS the respective units are thousandths of the native velocity or length unit.
- `seed_effects.csv` gives signed percentage changes in RMSE, 100 × (arm/reference − 1). A negative value favors the arm. `seed_ranges.csv` lists the minimum and maximum signed changes across the three trained models. These are descriptive ranges. The test windows are shared across the three seeds. The seeds do not increase the number of independent flow trajectories.
- `seed_check.json` records checkpoint hashes, per-source counts, the match against the overlapping seed-11 per-window results in the parent experiment and numerical comparisons of the static predictions.
