# Independent velocity fields from Poseidon

The two external test families are [NS-BB](https://huggingface.co/datasets/camlab-ethz/NS-BB) and [NS-SVS](https://huggingface.co/datasets/camlab-ethz/NS-SVS). Both dataset cards give the [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) license. The source is Herde M, Raonić B, Rohner T, Käppeli R, Molinaro R, de Bézenac E and Mishra S, [Poseidon: Efficient Foundation Models for PDEs](https://doi.org/10.52202/079017-2311), NeurIPS 37 (2024).

NS-BB starts from evolved Brownian bridges and NS-SVS from sinusoidal vortex sheets. Both solve incompressible Navier–Stokes flow on the unit square. The local protocol was fixed before examining velocities and was not registered in a public registry. The two families share a simulation source.

## Reproduction

Use the Python dependencies of the original v1.0.2 archive, including NumPy, PyTorch and h5py. The published [v1.0.2 release](https://github.com/Zex0623/fixed-budget-flow-coding/releases/tag/v1.0.2) supplies the predictor, normalization, scripts and original control codecs. Run the commands below in the directory containing this file, replacing RELEASE with the archive path or its extracted root.

```text
python -B fetch_poseidon.py
python -B export_poseidon.py --release RELEASE
python -B old_baselines.py --release RELEASE
```

The fetcher uses HTTPS byte ranges, verifies source dimensions and hashes of both original velocity subsets and caches data under cache/. If interrupted, run the same fetch command to reuse finished blocks. A separate argument NS-BB or NS-SVS restricts retrieval to that family. Both are required for prediction. The downloaded files are pinned to repository revisions in protocol.json. Source manifests include the range hashes and the exact extracted-array hash. The full multi-gigabyte files need not be downloaded. The local protocol hash uses CRLF newlines as in the original Windows file.

## Sampling and transfer

Following the lexicographic order in the distributor's assemble_data.py, velocity_9.nc is the final shard. Each family contributes the last 32 trajectories in that file, indices 1145 through 1176, zero based. The 21 frames span native times 0 through 1. The horizontal and vertical velocities are transposed from stored x,y order to y,x. The passive tracer is omitted. Frame 10 is the last observation. Temporal strides 1 and 2 correspond to native time increments 0.05 and 0.10. Each window uses six historical and four future frames.

Each 24 by 32 crop uses spatial stride s in {1, 2, 4}, beginning at row 64−12s and column 64−16s. Spatial subsampling also changes the field of view. The three crops and both temporal strides share a trajectory. All 384 windows enter the analysis. The eight pre-existing shear-flow trajectories do not enter these two samples.

Forecasts use the original PIV seed-11 checkpoint. The transfer convention follows the shear-flow experiment. One native velocity unit maps to 0.05 m/s. Length is scaled by the mean PIV grid spacing divided by s/128. Time is scaled by the ratio of length and velocity scales. This preserves displacement in grid cells. Velocity and length RMSEs are expressed in thousandths of the native velocity and length units, respectively.

## Outputs

- poseidon.npz is generated locally. Arrays forecast, adv, persist and static are normalized forecasts. The static control turns off the neural weight update at inference. The shared spatial weight array is the square root of W. The arrays history and truth are velocities after conversion to m/s. Use forecast × scale + mu to undo normalization. The fields family, trajectory, stride and spatial_stride identify observations. The arrays speed, length, spacing and dt specify the conversion and predictor grid. poseidon_manifest.json records the checksums.
- baseline_windows.csv contains the four original predictors before coding and with both original 16-bit-index control packets at all three lengths. Raw rows use a nominal budget of zero. Weighted coding MSE divides the mean weighted squared error by the spatial mean of W. The position error averages the squared Euclidean distance of vorticity centroids over four leads. The displacement error uses the lead-four minus lead-one vector. Each centroid is computed within the fixed ROI using squared vorticity from centered differences. All paired centroids were defined.
- baseline_summary.csv pools errors by averaging squared errors before taking a square root. baseline_intervals.csv gives paired differences in RMSE. Each family uses 10,000 whole-trajectory resamples, seed 20261213, with crops and strides kept together. The reported percentile intervals are pointwise.
- baseline_diagnostic.csv and baseline_classes.csv evaluate the original fixed 0.515 decision. A window is positive when the temporal-mean coding RMSE is at least 1.05 times joint coding RMSE. Stride-specific classification counts are exploratory. Missing sensitivity or specificity means the corresponding class was absent. An observed rate of 100% may have a degenerate empirical bootstrap interval.
- The compact and adaptive packet comparison uses the same frozen fields with the separate adaptive coding implementation.
