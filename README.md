# Joint allocation of temporal modes and coefficient precision for fixed-length coding of short-horizon flow forecasts

[Release v1.5.0](https://github.com/Zex0623/fixed-budget-flow-coding/releases/tag/v1.5.0) · [Download the complete study archive](https://github.com/Zex0623/fixed-budget-flow-coding/releases/download/v1.5.0/WindField_Code_Data_Results.zip)

Download **WindField_Code_Data_Results.zip** from Assets. Extract it once into an empty directory. The named attachment includes the processed inputs used in the experiments, the fitted predictors, numerical results and code. GitHub's automatically generated source downloads omit the large inputs and fitted weights.

## Physical fidelity in v1.5.0

This release adds the three-format comparison for Section 4.11, Figure 12 and Appendix G. The same frozen forecast is encoded with adaptive binary16 coding, a fixed calibrated pair and per-packet joint selection. The three budgets are 160, 288 and 544 bytes. The archive contains all 10,380 validation packet records and 22,842 test packet records across 2,538 forecast windows, including paired comparisons and the source data for Figure 12. The forecast weights and coding algorithm are unchanged.

The [physical fidelity guide](physical_fidelity/README.md) describes the units, sampling groups, calibration and bootstrap. The [figure](physical_fidelity/results/Figure_12.pdf) uses the original timing study in panel (b). For a full offline replay of the new analysis, install the dependencies below, then run the following commands in the extracted directory. Use an empty work directory outside the package. Allow 3 GB of free scratch space for this step.

    python -B reproduce.py verify
    python -B reproduce.py fidelity --work ../windfield-fidelity

The fidelity command regenerates validation and test forecasts, checks the packet digests and numerical summaries, and draws Figure 12. It uses the previously published inputs included here. The example, tables and full commands below cover the earlier studies. Run fidelity separately from full.

## Earlier allocation controls


At 288 bytes we compared joint selection with a control that fixes amplitudes at eight bits and still adapts the temporal mode count. The [control analysis](analysis/controls.md) reports paired displacement errors for Table F.6, coding errors in the atmospheric cases, the distribution of gains by trajectory and velocity errors for three predictor seeds. These comparisons use the same forecasts and packet records as v1.3.0. The fitted models and encoder are unchanged.

    python -B analysis/allocation_checks.py --work ../audit-controls

The [other analyses](analysis/README.md) include the paired comparisons for Table 7, single-parameter controls and the matched-sampling SPERR check for Tables F.4 and F.5.

## Quick checks

Run these commands from the extracted directory with 64-bit Python 3.12. File verification uses only the standard library. The example and table checks use NumPy and pandas.

    python -B reproduce.py verify
    python -m pip install numpy==2.5.3 pandas==3.0.6
    python -B reproduce.py example
    python -B reproduce.py tables --work ../windfield-tables

The example reproduces Figure 1 for NS-SVS trajectory 1129 at forecast origin 10. The encoder selects two temporal modes and 128 ten-bit amplitudes. The 288-byte packet has a weighted coding RMSE of 3.91798 in thousandths of the native velocity unit. The table check reaggregates the archived measurements and compares them with the reference results.

## Recompute the experiments

The encoder compares 20 pairs of temporal mode counts and amplitude precisions using the forecast alone. It leaves the fitted predictors unchanged. With the dependencies installed, the study runs offline on a CPU. Use an empty work directory outside this package and allow at least 1.5 GB of working space in addition to the archive, extracted files and Python environment.

    python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
    python -m pip install -r requirements.txt
    python -B reproduce.py full --work ../windfield-full

To include ZFP, SZ3 and SPERR, use this variant of the full run in a compatible environment. The recorded comparison used 64-bit Windows, Python 3.12 and the filter versions listed in the scientific directory.

    python -m pip install -r supplement/scientific/requirements.txt
    python -B reproduce.py full --scientific --work ../windfield-scientific

The tables and full commands also recompute the additional comparisons from archived packet measurements. The full command with --scientific regenerates the matched-sampling SPERR streams before checking their aggregated errors. Both table and full runs check the four allocation-control CSV files. To run just the SPERR and conditional checks, see [analysis/README.md](analysis/README.md).

The full run generates forecasts from the archived models, compares coding choices, checks sampling controls and seed sensitivity, regenerates Figure 1 and checks numerical results. Elapsed timings are hardware dependent. To measure them separately, follow [the timing protocol](supplement/timing/README.md) with the generated raw/ directory as --multi, multi/original_packets.csv.gz as --packets and followup/results/original.csv.gz as --joint-packets, all relative to the chosen work directory. Select an available logical CPU.

## How the files correspond to the paper

| Evidence | Files |
| --- | --- |
| Validation and packet diagnostics, Section 4.11 | physical_fidelity/calibration/ and physical_fidelity/results/*.csv.gz |
| Tables G.1–G.3 and Figure 12 | physical_fidelity/results/summary.csv, paired.csv, contributions.csv, figure12.py and timing_summary.csv |
| Packet encoder, decoder and worked example | supplement/followup/model.py, precision.py in the same directory, and supplement/example.npz |
| Repeated forecasts at fixed sampling, Table 4 | supplement/crops/ and supplement/multi/ |
| Joint allocation and physical errors, Tables 5 and 6 | supplement/followup/results/ |
| Measured wakes and shear flow, Table 7 | analysis/results/posthoc.csv |
| Conditional parameter comparisons, Table F.4 | analysis/results/conditional_comparisons.csv |
| Matched SPERR calibration, Table F.5 | analysis/results/sperr_choices.csv, sperr_audit_cal.csv.gz and sperr_audit_test.csv in the same directory |
| Eight-bit control, Table F.6 | analysis/results/wake_controls.csv |
| Trajectory gains and original flow cases, Section 4.4 | analysis/results/per_trajectory.csv and source_comparison.csv |
| Joint allocation by predictor seed, Section 5.3 | analysis/results/predictor_seeds.csv |
| External compressors and timings, Tables E.8 and E.9 | supplement/scientific/results/ and supplement/timing/ |
| Fitted weights, original flow cases, adaptive controls, Table E.7 and Appendix B | prior/v1.1.0/WindField_Code_Data_Results.zip |

See [the study guide](supplement/README.md) for the detailed mapping and [data credits](DATA_SOURCES.md) for processing and license terms. The 96 repeated trajectories contribute 1,152 forecast windows. Of these, 64 also appear in the earlier evaluation. Keep the 32 additional trajectories separate from the 64 calibration trajectories. Resampling uses trajectories as units. Timing, repeated packets and different seeds do not add independent trajectories.

### Reproduce the earlier analyses or train predictors

The file under prior/v1.1.0/ is the complete, byte-identical v1.1.0 attachment. Leave it intact for the commands above. To reproduce the earlier comparisons, extract that file to a separate directory and follow its README.md. From that directory, run the following commands.

    python -B reproduce.py verify
    python -B reproduce.py full
    python -B planning/replay.py

That release includes the original v1.0.2 archive under base/, its training configurations, processed datasets and individual case records. Retraining instructions are in the v1.1.0 README. Training is optional and may change predictions across environments. The reported coding comparisons use the supplied fitted weights. No second data download is required.

The Poseidon subsets, including the supplied example, are for noncommercial use under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Other data retain the terms stated by their respective providers.
