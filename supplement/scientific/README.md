# Scientific-compressor comparisons on Poseidon forecasts

These experiments use the normalized float32 velocity forecasts and reference arrays from the two Poseidon flow families. The predictor, forecast, spatial weights and test windows are held fixed within each comparison. The 32-trajectory and 16-trajectory cohorts serve different purposes. Do not pool their windows.

## Reproduction

The recorded environment used Python 3.12.16 on 64-bit Windows. Install the packages in requirements.txt in a compatible environment. The Python wrappers are [zfpy](https://pypi.org/project/zfpy/), [pysz](https://pypi.org/project/pysz/) and [hdf5plugin](https://github.com/silx-kit/hdf5plugin) with its embedded [H5Z-SPERR](https://github.com/NCAR/H5Z-SPERR) filter. HDF5 is accessed through h5py. An HDF5 file is never transmitted.

For the original screening cohort, pass the intact [v1.1.0 archive](https://github.com/Zex0623/fixed-budget-flow-coding/releases/tag/v1.1.0) as the positional argument. The script checks its SHA-256 against protocol.json. Run the following commands from this directory. Each run uses the same output directory. The optional --work argument relocates the temporary codec modules and in-memory HDF5 work path. The optional --out argument changes the location for result tables.

```bash
python run_scientific.py WindField_Code_Data_Results.zip
python run_sensitivity.py WindField_Code_Data_Results.zip
python run_axes.py WindField_Code_Data_Results.zip
python analyse.py
```

For the independent trajectory comparison, supply the file of additional windows and the directory containing precision.py, adaptive_codec.py, enum_codec.py and results/additional.csv.gz. A separate reference file can be supplied with --reference. The following command assumes adjacent multi and followup directories. Replace the relative paths if the files are elsewhere. The original archive is unnecessary at this stage.

```bash
python run_heldout.py WORK/additional.npz --followup ../followup
```

The two stages can be reproduced separately. The held-out run reads the fixed options in heldout_protocol.json. It never selects a compressor configuration using a held-out outcome.

## Cohorts and comparisons

1. The screening cohort comprises 32 trajectories per family with six spatial and temporal sampling combinations per trajectory, for 192 windows per family. The direct experiment used two layouts, each with and without root spatial weighting. The following sensitivity experiments investigated offset removal, temporal averaging, component separation, tiling and axis order. These extra comparisons were exploratory. The full screen has 68 scientific-compressor configurations per budget (16 ZFP, 16 SZ3, 36 SPERR), plus three archived transform controls. The controls m4, adaptive and enum are the four-mode direct-index, adaptive direct-index and adaptive enumerative-index packets with binary16 amplitudes, respectively. The script reconstructs their packets and checks all five per-window squared errors against the archived records.
2. Within each family, byte ceiling and scientific compressor, the screening procedure retained the single fixed configuration with the lowest pooled weighted coding RMSE among configurations that successfully reconstructed all 192 windows. This gives 18 fixed options. The screen records retrospective comparisons. The per-cohort minimum is not a per-window choice.
3. The additional sample contains trajectories 1129 through 1144 within each family. Each trajectory contributes 12 overlapping forecasts at issue indices 5 through 16, with temporal stride one and spatial stride two. The original sample used trajectories 1145 through 1176. The new code checks the indices, replays the joint precision and temporal-prefix encoder on all 1,152 window-budget pairs and compares its per-window measurements with the supplied reference table. The three scientific compressors are rerun from the original normalized forecasts with the frozen options. All 3,456 scientific streams fit the assigned ceiling. The two samples differ in both the trajectories and the distribution of sampling conditions.

## Stream accounting

Each complete scientific stream receives a ceiling of 160, 288 or 544 bytes. The scientific controls can use all of those bytes. No common 32-byte application header is imposed on them. Array dimensions, scalar type, layout, weighting, codec, budget and stream boundaries are assumed available to the receiver. Any native stream metadata and transmitted offsets are charged. Variable-length scientific streams may leave bytes unused. No stream is truncated. Transform packets include their 32-byte header and padding. Each attempted stream has a fit flag and stored byte count or a missing value if it could not be encoded within the limit.

- ZFP runs in fixed-rate mode without a ZFP header. For an allowance A after overhead and n blocks, the integer block budget is floor(64 floor(A/8)/n) bits. The rate is the block budget divided by 4 to the power of the dimension. Native 64-bit word alignment is charged. Decoding uses only the received stream and shared format.
- SZ3 uses INTERP_LORENZO, absolute error mode and a single worker. The sender tries bounds 2^(j/4) for integer j from −24 to 40 in increasing order in the normalized transformed units. It retains the first complete stream that fits. The decoder recovers the bound from the native bytes. For two separately coded components, a 2-byte field carries the length of the first stream. At 160 bytes these two-component SZ3 arms did not fit. Their failures are retained in the screening records.
- SPERR operates on one full 2-D or 3-D chunk for each encoded array. Only the filter payload is sent. The sender reads the raw filtered bytes and writes them to a fresh receiver dataset with a fixed nominal rate setting of 0.5 and the same shape and axis order. The receiver never sees the uncompressed sender data. The nominal rate for a volume of V values is 8(A−45.25)/V bits per value in 3-D or 8(A−27.25)/V in 2-D, calibrated on synthetic noise to account for stream framing. The complete output determines the actual byte count. Oversized streams trigger a reduction of one target byte on each retry. Compression and decoding use the embedded SPERR filter with no missing-value substitution.

## Array conventions

Each window has four leads, two velocity components and a 24 by 32 spatial grid. Weighted configurations multiply the input by the square root of the common spatial weight at each point before compression and divide by that factor after reconstruction. Unweighted configurations bypass this step. The evaluation weights are identical for every method. Centering is performed in the prepared coordinates. Each transmitted scalar offset is a little-endian float32. Centered configurations subtract the mean of each component over its four leads and spatial grid (8 bytes total), except center_lead3d, which transmits one mean per lead and component (32 bytes). The receiver restores those offsets.

| Layout family | Representation |
|---|---|
| component-major, lead-major | One 8 by 24 by 32 volume. Component-major puts the four successive leads of a component together. Lead-major alternates components within each lead. |
| center3d, center_lead3d | Component-major volume with the stated offsets. |
| mean2d, center_mean2d | Four-lead mean of each component. The two planes form a 48 by 32 image. The decoded mean is repeated at all four leads. |
| split3d, splitswap | One 4 by 24 by 32 volume per component. The latter enables SPERR rank-order swap. |
| splitmean, splitmean_swap | A 24 by 32 temporal mean per component. The latter enables the swap. |
| splitrows, splittile | Four frames per component in a 96 by 32 stack or a 48 by 64 mosaic. |
| splitdct | Each component encodes a 48 by 32 stack of the first two orthonormal temporal DCT planes. Omitted modes are zero. |
| center3d_swap, center3d_major_swap | Centered volume in component-major or lead-major order with the SPERR swap. |
| center_mean2d_swap | Centered temporal mean in a 48 by 32 image, with swap. |
| center_mean2d_h, center_mean2d_hswap | Centered temporal mean in a 24 by 64 image with components side by side. The latter enables the swap. |

Split modes divide the available bytes equally between components. For a centered temporal mean, subtraction occurs before averaging and only the two component offsets are sent. At 288 bytes all selected scientific controls use a temporal mean. They therefore predict zero centroid displacement. The selected SPERR configurations use weighted vertical stacking in NS-BB and unweighted horizontal tiling in NS-SVS, both with rank-order swap. In each case, the two offsets occupy 8 bytes and the SPERR stream occupies 280 bytes.

## Endpoints and files

Weighted coding mean squared error divides the sum of locally weighted squared velocity differences by the total weight over the same entries. Coding errors use the uncompressed forecast as reference. The total velocity error instead uses the future simulation. The displacement metric compares lead-four minus lead-one vectors of the squared-vorticity centroid within the prescribed region. Position error averages squared Euclidean distances to the reference centroid at all four leads. Velocity and distance RMSE use thousandths of the native simulation units. The square root follows pooling of all relevant squared errors. When a reconstruction has zero squared vorticity throughout the region at any lead, its centroid metrics are undefined. Those pairs are omitted only from the centroid analysis. At 160 bytes the held-out SZ3 runs yielded defined centroid metrics in 103 NS-BB and 21 NS-SVS windows. At 288 and 544 bytes all paired held-out centroids were defined.

- results/windows.csv.gz, sensitivity_windows.csv.gz and axis_windows.csv.gz contain the complete screening rows. Layout, weights, actual bytes, codec setting, stream hash and per-window squared errors are included. The three source protocol files describe the stages. In the direct experiments min_seen_bytes is the smallest stream seen up to the first fitting trial. For an unfitted stream the byte and error fields remain blank.
- results/summary.csv and paired.csv give coverage and pointwise paired effects for all configurations. The best_complete.csv table records the 18 retained options. The table excludes incomplete configurations. Only the screening script can change this derived table. It does not change the fixed options for the additional trajectories.
- results/heldout_windows.csv.gz, heldout_summary.csv and heldout_paired.csv record the additional comparison. Differences are joint minus the named scientific control. Negative differences favor joint coding. The file heldout_check.json records the input and reference hashes and numerical checks.
- The intervals resample whole trajectories within each family, keeping all observations from a trajectory together. Each comparison uses 10,000 draws and NumPy seed 20261213. Paired intervals report the 2.5th and 97.5th percentiles without a multiplicity adjustment. The screening analysis uses multinomial draw counts. The additional analysis draws trajectory indices directly. The number of usable draws is reported when some paired centroids were undefined.

WORK is the absolute output directory passed to multi/make_multi.py with --work. The integrated runner uses its raw directory.
