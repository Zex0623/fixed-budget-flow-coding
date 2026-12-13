# Conditional comparisons and matched-sampling checks

These post hoc analyses use the fitted forecasts from seed 11. They quantify the effect of releasing one allocation constraint at a time, examine the effect of SPERR calibration under matched sampling, and compare errors in several measured and simulated flows.

## Reproduction

Use the complete release attachment with 64-bit Python 3.12 and run the commands from its extracted root. The analysis and supplement directories should be siblings. Use a separate, empty output directory for each run. The script reads the archived inputs and leaves the reference results intact.

The first command requires NumPy and pandas. It recomputes the conditional comparisons, selects the matched SPERR configurations from the archived loss records, computes the paired intervals and compares the three summary tables with their archived values.

    python -B analysis/replay.py --work ../audit-tables

To regenerate the SPERR streams as well, install the dependencies in supplement/scientific/requirements.txt and generate the raw forecasts with the full replay described in the main README. Point --raw to the directory containing original.npz and additional.npz.

    python -B analysis/replay.py --raw ../windfield-scientific/raw --work ../audit-streams

The second command verifies array hashes against the manifests in supplement/multi/, invokes the SPERR filter through the same in-memory routines as the scientific controls, and checks both per-window files in addition to the tables. The recorded platform used the versions in supplement/scientific/requirements.txt. Both commands are offline. Use --supplement PATH if the supplement is in a different location.

## Conditional allocation

For each budget and each family, 32 original trajectories with 12 forecast origins each determine one fixed pair of mode count m and amplitude width p. The selected pair minimizes mean weighted coding MSE on these 384 forecasts. We evaluate it on 16 distinct additional trajectories from the same family at the same 12 origins. All candidate errors come from the decoded packets in supplement/followup/results/. The joint method chooses among four temporal prefixes and five widths for the same forecast.

In results/conditional_comparisons.csv, fixed_m and fixed_p give the calibrated values. The following descriptions apply to the alternative used as the reference.

| Alternative | Choice on each forecast |
| --- | --- |
| binary16 | Fix half precision and choose m. |
| fixed | Keep both calibrated values. |
| vary m | Keep the calibrated width and choose m. |
| vary p | Keep the calibrated mode count and choose p. |
| m2 p10 | Use two modes and ten bits throughout. |

The vary m and vary p rows give conditional comparisons. Their gains cannot be added to obtain the effect of the full search. The extra m2 p10 control coincides with the calibrated pair in some settings.

## Matched-sampling SPERR analysis

At 288 bytes, each original trajectory contributes forecasts at indices 5 through 16 on the same 24 by 32 crop, at spatial stride two and temporal stride one. The 36 configurations come from the layouts and weighting options in supplement/scientific/. Preparing a weighted input and undoing the weights during decoding is one option. The score always uses the same spatial weights for every method. Transmitted offsets count against the byte budget. A split representation divides the remaining capacity equally between two component streams.

- results/sperr_audit_cal.csv.gz contains 27,648 weighted squared errors from 768 calibration forecasts and 36 configurations. At origin 10, the 2,304 common scores are checked against the original mixed-stride experiment.
- A configuration must decode all 384 calibration forecasts in a family. The lowest mean weighted coding MSE among eligible configurations determines the matched choice before the additional trajectories are evaluated.
- results/sperr_audit_test.csv contains the matched choice and the original mixed-stride choice, evaluated on 192 additional forecasts per family. The two choices coincide for NS-SVS, giving 576 rows across three distinct family and configuration pairs. Rows can be joined by flow, trajectory and issue to the joint method in supplement/followup/results/additional.csv.gz, where cluster denotes trajectory.
- results/sperr_choices.csv identifies the two selection policies and reports weighted coding RMSE on the matched calibration and test sets. The original choice was learned on the mixed-stride set. The matched calibration error for that choice is a descriptive comparison.

## Outcomes and uncertainty

In results/posthoc.csv, enum16 compares joint selection with adaptive temporal coding using the same enumerative index format and binary16 amplitudes. The sperr_align rows compare joint selection with SPERR under matched calibration. All comparisons in this file use 288 bytes. The nf column counts flow groups in a row. Each estimate concerns one group.

Weighted measures coding error relative to the uncompressed forecast. Total measures velocity error relative to the subsequent flow. Disp measures the error in first-to-fourth-lead displacement of the centroid weighted by squared vorticity. Position pools centroid location errors over the four leads. The three-dimensional atmospheric cases have no planar centroid outcome. The PIV units are mm/s and mm. The atmospheric unit is m/s. The Poseidon and shear-flow values use thousandths of their respective native velocity and length units.

The code pools squared errors over windows and then takes the square root. Change equals joint RMSE minus reference RMSE. Positive percentage gains indicate lower error with joint selection. In posthoc.csv, lo and hi refer to the change and gainlo and gainhi refer to the percentage gain. In conditional_comparisons.csv, lo and hi refer to the percentage gain.

Pointwise 95% intervals use the 2.5th and 97.5th percentiles of 10,000 paired bootstrap draws. Both analyses start an independent NumPy generator with seed 20261213. Each draw keeps forecasts and methods in the same cluster together. The allocation and SPERR intervals condition on the selected calibration configurations. There is no adjustment for multiple comparisons.

| Flow | Resampling unit |
| --- | --- |
| NS-BB, NS-SVS | Complete trajectory within each family |
| Independent cylinder wake | Complete recording sequence within each Reynolds number |
| Airfoil wake | One-second block within each recording portion, including all crops and strides |
| Shear flow | Complete trajectory within each Reynolds number |
| AWESCO, PALM, original cylinder wake | Blocks of 30 seconds, 20 minutes and 5 seconds, respectively, within their source cases |

Calibration, additional and mixed-stride windows share the identifiers and overlaps described in supplement/README.md. No bootstrap treats different configurations of the same window as additional independent observations.

See [the additional controls](controls.md) for the eight-bit comparison in Table F.6 and the atmospheric, trajectory and predictor-seed results.
