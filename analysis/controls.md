# Additional allocation and predictor controls

Run the following from the extracted release root with Python 3.12, NumPy and pandas. The program reads the archived window errors in supplement/followup/results/ and the SPERR calibration and test scores in analysis/results/. It writes four CSV files to an empty directory and checks them against analysis/results/. Use --supplement PATH if the study files are elsewhere.

    python -B analysis/allocation_checks.py --work ../audit-controls

These post hoc analyses use 288-byte packets and the same uncompressed forecast for all encoders in each comparison. The first three tables use predictor seed 11. The last table compares fitted predictors. The main replay instructions explain how to regenerate the underlying data.

## Paired comparisons

In wake_controls.csv, joint selects the temporal prefix and amplitude precision together. All alternatives use enumerative indices.

- enum16 selects the prefix at half precision.
- fixed8 selects the prefix at eight bits per amplitude.
- four admits all four temporal modes and selects the amplitude width.

Weighted measures the weighted coding error relative to the forecast. Total measures velocity error relative to the subsequent flow. Disp measures the error in the displacement vector of the squared-vorticity centroid between the first and fourth leads. Position measures its location error across all four leads. The two measured wakes use mm/s and mm. Shear flow uses thousandths of the native velocity and length units.

Ctrl and joint are root-mean-square errors (RMSE) pooled over windows. Delta is joint minus control. Gain is 100 times one minus their ratio, positive when joint reduces error. Columns lo and hi bound the difference, while gain_lo and gain_hi bound the percentage gain. The pointwise 95% intervals use the percentiles of 10,000 paired bootstrap samples, with a NumPy generator seeded at 20261213. Within each stratum, we draw clusters with replacement and retain every window and method in a selected cluster. We divide summed squared errors by the resampled count of windows before taking the square root.

| Flow | Sampling unit | Stratum |
| --- | --- | --- |
| Cylinder wake | Recording sequence | Reynolds number |
| Airfoil wake | One-second block | Recording portion |
| Shear flow | Complete trajectory | Reynolds number |

The binary16 comparison uses the same estimand as posthoc.csv. These independent bootstrap implementations sample clusters in different orders, so the last digits of interval endpoints can differ. The intervals are unadjusted for multiple comparisons.

## Trajectories and source cases

In per_trajectory.csv, errors are weighted mean squared errors (MSE) over the 12 forecast origins of each additional trajectory. Velocity units are thousandths of the corresponding native velocity unit before squaring. The control column identifies the calibrated format. At fixed sampling, 32 original trajectories in each family determine one mode count and width and one SPERR configuration. The script evaluates these choices on the other 16 trajectories per family and checks that joint attains the minimum among the 20 formats in each window.

The printed RMSE reductions compare the square roots of pooled MSEs. The three largest contributions are ranked by the decrease in MSE relative to the calibrated format. Their share divides their summed decreases by the sum over all 16 trajectories, each with the same number of origins.

The file source_comparison.csv reports RMSE for the atmospheric cases (m/s) and the original cylinder wake (mm/s). Coding denotes unweighted coding error. The weighted and total columns follow the definitions above.

## Predictor seeds

The file predictor_seeds.csv reports end-to-end velocity RMSE with joint allocation. The script verifies the summary values against seed_windows.csv.gz. The column full_minus_static is the effect of enabling the neural correction. Positive differences indicate higher error when enabled. The two Poseidon families use the original mixed-stride windows here. Frozen advection and persistence appear only for seed 11. Empty cells for these baselines at the other seeds are intentional. The simulation cases use thousandths of the native velocity unit and the measured wakes use mm/s.
