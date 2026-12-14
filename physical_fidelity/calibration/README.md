# Calibration on validation forecasts

Use the dependencies listed at the root of the extracted v1.5.0 release. From that root, run the following command with a new scratch directory and a separate output directory.

~~~sh
python -B physical_fidelity/calibration/calibrate.py . --scratch ../check/validation --output ../check/calibration
~~~

The script checks the study input hashes, model files and validation arrays. For each seed-11 predictor it reconstructs each forecast from the six observed velocity fields using the training normalization. Forecast origins follow the validation intervals and strides in Table 1. The four-lead horizon determines whether a window fits in its segment. Neither the future fields nor the test windows enter the calibration score.

Each validation forecast yields 20 candidate packets at each of three byte budgets. The script serializes and decodes all 10,380 packets. The weighted coding mean squared error is the sum of squared velocity differences between the decoded and uncompressed forecasts multiplied by their spatial weights, divided by the sum of those weights over all leads, components and grid points. For each source and budget the selected pair minimizes the arithmetic mean of this error over its validation windows. Exact ties favor more modes, then greater precision.

| Source | Validation windows | 160 bytes | 288 bytes | 544 bytes |
|---|---:|---:|---:|---:|
| AWESCO c0 | 30 | (1, 6) | (2, 6) | (2, 6) |
| PALM | 19 | (1, 6) | (1, 6) | (1, 6) |
| Original cylinder PIV | 124 | (2, 8) | (3, 8) | (4, 8) |

Each pair gives the admissible temporal mode count and the number of bits per amplitude. A mode count of one retains the constant temporal mode. The error values in this directory refer to the validation forecasts.

- `calibrated_pairs.csv` contains the nine selected pairs.
- `validation_summary.csv` reports all 180 combinations of source, budget and format.
- `validation_packets.csv` contains each forecast origin, packet capacity and weighted coding error. Frame indices start at zero and identify the last observation.
- `validation_inputs.json` records the release, model and source file digests, software versions, validation intervals and strides.

The error units in the CSV files are the listed velocity unit squared for MSE and the listed velocity unit for RMSE. The score for AWESCO and PALM uses m/s. The original cylinder measurements use mm/s.
