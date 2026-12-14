# Physical fidelity of enumerative forecast coding

These files accompany Section 4.11, Figure 12 and Tables G.1–G.3. Section 4.4 also uses the fixed-pair shares. The [complete v1.5.0 archive](https://github.com/Zex0623/fixed-budget-flow-coding/releases/download/v1.5.0/WindField_Code_Data_Results.zip) includes the inputs and fitted predictors. The experiments run offline after installation of the dependencies. The analysis uses the same model and codec as v1.4.0.

## Reproduce

The reference environment used 64-bit Python 3.12.16, NumPy 2.5.3, SciPy 1.18.1, pandas 3.0.6, PyTorch 2.14.1+cpu and Matplotlib 3.11.2 on Windows. Keep Python assertions enabled. From the extracted **release root**, follow the installation instructions in README.md, then run the first two commands. The third independently regenerates the figure from the supplied results.

~~~sh
python -B reproduce.py verify
python -B reproduce.py fidelity --work ../windfield-fidelity
python -B physical_fidelity/figure12.py ../plots-from-supplied
~~~

The fidelity command requires an empty output directory outside the release. It regenerates the calibration CSVs, reconstructs the forecasts, runs the three encoders, decodes their packets, computes errors, resamples paired clusters, checks the results and writes the plots. To run each step separately, use the following commands from the same release root and choose a fresh scratch directory.

~~~sh
python -B physical_fidelity/calibration/calibrate.py . --scratch ../check/validation --output ../check/calibration
python -B physical_fidelity/prepare.py . ../check/replay
python -B physical_fidelity/evaluate.py ../check/replay ../check/results --validation ../check/calibration/calibrated_pairs.csv
python -B physical_fidelity/analyze.py ../check/results
python -B physical_fidelity/verify.py --compare ../check/results
python -B physical_fidelity/figure12.py ../check/plots --results ../check/results
~~~

The input manifest study_inputs.sha256 pins the exact study files used in the original experiments. The archive hash in calibration/validation_inputs.json identifies the original v1.4.0 source, not the v1.5.0 download. Both readers also accept that original attachment for backwards compatibility. A second download is unnecessary. The verification step expects identical packet digests. Floating-point results can vary with the environment. Dataset attribution and terms are given in DATA_SOURCES.md.

## What the files measure


* calibration/ documents the 173 validation forecasts and 10,380 serialized candidate packets. We selected one temporal mode count and amplitude width per source and byte budget using the uncompressed forecasts alone. We transferred c0 parameters to c1 and c2, and the original cylinder parameters to the external wakes, periodic shear flow and the original mixed-stride Poseidon windows. PALM used its own validation forecasts.
* For the additional fixed-sampling trajectories, the calibrated pair minimizes the average weighted coding MSE over 32 original trajectories × 12 origins in each family and at each budget. The script derives it from the archived candidate scores in supplement/followup/results/original.csv.gz. Sixty-four of those calibration windows overlap the original mixed-stride experiment. None is an additional test trajectory. The two Poseidon cohorts are reported separately.
* results/source.csv.gz has 468 forecast windows, external.csv.gz has 1,302, poseidon.csv.gz has 384 original mixed-stride windows and additional.csv.gz has 384 windows at fixed sampling. Each window contributes nine rows covering 160, 288 and 544 bytes and three formats, for 22,842 complete packets. Rows include a SHA-256 digest of the serialized packet. Method enum16 adapts the mode count at binary16 precision. Method calibrated fixes both parameters. Method joint selects both parameters per packet. All three use enumerative position codes. The fixed eight-bit, variable-mode control in Table F.6 is a different comparison.
* In the per-packet files, weighted and coding are weighted and unweighted velocity MSE against the uncompressed forecast. The remaining diagnostics use subsequent reference fields. The total column gives domain velocity MSE. Energy_pct denotes the absolute relative error in the mean kinetic energy per unit mass, in percent. Spectrum divides the sum of absolute errors in the three band means by the sum of the reference band means. We removed each horizontal plane mean, applied a separable Hann window, then computed mean power over three radial bands, excluding the zero frequency. The cutoffs are 1/3 and 2/3 of the normalized corner radius.
* Vort and vort_roi are MSEs for the vorticity component normal to the plane, over all interior horizontal points and the region of interest, respectively. Div is the MSE of divergence at interior points in three dimensions. In planar cases disp is the squared Euclidean error of the displacement of the centroid of squared vorticity between leads one and four, and position is the mean squared position error over all four leads. The unused dimensions are empty. No planar divergence constraint is assumed.
* results/summary.csv gives the square root of each pooled MSE. Energy_pct and spectrum are window means without a square root. Velocity units are m/s for AWESCO and PALM, mm/s for PIV and thousandths of the native velocity unit for simulations of planar flows. Displacements are in mm for PIV and thousandths of the native length unit for planar simulations. Derivatives use inverse seconds or inverse simulation time. Table G.1 scales both derivatives by 1,000 and reports them in thousandths per second. Table G.2 combines four planar flows. Table G.3 keeps sampling cohorts separate.
* results/paired.csv includes 936 contrasts. Difference is method minus reference, and percent is 100 × (method/reference − 1). For energy_pct the absolute difference is in percentage points. The limits lo, hi and p_lo, p_hi are the 2.5th and 97.5th percentiles of absolute and relative differences. The stratified paired bootstrap uses 10,000 draws with NumPy seed 20261214, resampling whole blocks, sequences or trajectories within strata. All methods in a draw use the same resampled clusters. Each draw recomputes pooled errors with its own number of windows. These are pointwise, exploratory intervals conditional on calibration. Figure 12d uses fresh draws across the three budgets. Endpoints can differ slightly from the earlier single-budget wake comparison in Table 7.
* results/contributions.csv records the fraction of the total decrease in weighted coding RMSE captured by the fixed pair on the additional trajectories at 288 bytes. For Half H, Fixed F and Joint J this percentage is 100 × (H − F)/(H − J). The relative decrease from F to J uses F as its denominator.
* timing_summary.csv is an unchanged copy of supplement/timing/timing_summary.csv in the release. Figure 12b uses its combined-family medians for enum16, joint_table and joint. These are the original single-thread timings from Table E.9 for 32 forecasts and seven timed rounds, excluding forecasting and file access. The new fidelity runs did not retime the codecs.
