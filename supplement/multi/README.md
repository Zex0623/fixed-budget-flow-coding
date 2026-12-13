# Fixed-sampling, repeated-issue experiment

The experiment holds sampling geometry and observation spacing constant while the forecast issue time changes. It tests the marginal benefit of selecting a temporal prefix separately for each packet. The design is exploratory. File plan.json records the local plan before re-extraction. Results for issue time 10 in the original trajectories had been seen in v1.1.0.

## Data and attribution

The [Computational and Applied Mathematics Laboratory, ETH Zurich](https://huggingface.co/camlab-ethz) provides [NS-BB](https://huggingface.co/datasets/camlab-ethz/NS-BB) and [NS-SVS](https://huggingface.co/datasets/camlab-ethz/NS-SVS) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/legalcode.en). The same noncommercial terms apply to the supplied crops. Source citation is Herde M, Raonić B, Rohner T, Käppeli R, Molinaro R, de Bézenac E and Mishra S, [Poseidon: Efficient Foundation Models for PDEs](https://doi.org/10.52202/079017-2311), NeurIPS 37 (2024). The four source manifests identify the pinned repository revisions and array checksums. The experiment omits the passive tracer, transposes the two velocity components from x,y to y,x array order, crops and subsamples the data, and applies the fixed unit conversions below.

The original group uses 32 trajectories per family at indices 1145–1176 in velocity_9.nc. The additional group uses the preceding 16 trajectories per family at indices 1129–1144. The additional trajectories were selected by index before their extraction. Both groups use the same simulation families. Together they comprise 96 distinct trajectories. The 24 × 32 grid samples y indices 40,42,…,86 and x indices 32,34,…,94. Spatial stride is 2 and temporal stride is 1. All 12 possible issue frames t = 5,…,16 are evaluated, using t−5 through t to predict t+1 through t+4. Indices are zero based.

The predictor is the original PIV seed-11 model. One native velocity unit maps to 0.05 m/s. Length is multiplied by the ratio of the mean original PIV grid step to 2/128. Time is multiplied by the length scale divided by 0.05. The predictor parameters, normalization, ROI and spatial weights stay fixed throughout. All RMSEs are expressed in thousandths of the corresponding native unit. Weighted coding MSE is the sum of weighted squared forecast reconstruction errors divided by the sum of weights. End-to-end velocity and centroid errors use the subsequent simulated fields. Centroids use squared vorticity in the fixed ROI. Displacement compares the first-to-fourth-lead vector and position pools all four lead-wise squared distances.

## Reproduction

Use Python with NumPy, PyTorch, h5py and the dependencies of [v1.1.0](https://github.com/Zex0623/fixed-budget-flow-coding/releases/tag/v1.1.0). Unpack its main archive. In the commands below replace ADAPTIVE with the path to the unpacked adaptive directory and RELEASE with its parent directory or the original archive file. Replace WORK with a writable scratch directory. The four cropped .npy files can be copied to WORK for offline replay in place of the first command. The fetcher reads only byte ranges of the pinned HDF5 shards and reuses complete cached ranges on restart.

Run the commands in the folder containing these scripts. To retain reference results unchanged, use a writable copy of this folder.

```text
python -B fetch_multi.py --adaptive ADAPTIVE --work WORK
python -B make_multi.py --release RELEASE --adaptive ADAPTIVE --work WORK
python -B pack_multi.py --adaptive ADAPTIVE --work WORK
python -B summary_multi.py
python -B check_multi.py --adaptive ADAPTIVE --work WORK
```

The two NPZ archives in WORK contain normalized predictions, converted observations and targets, predictor scales, grid spacing, crop identifiers, issue times and ROI arrays. The released code builds and decodes 34,560 actual packets for the full predictor. There are 1,152 windows, three budgets (160, 288 and 544 bytes), two support representations (direct fixed-width and enumerative) and five choices per representation (four fixed prefixes and the adaptive search). Each adaptive decoded loss is checked against its selected fixed prefix and the minimum over the four candidates. All paired centroids were defined. The two compressed packet tables can be summarized without data downloads by running only summary_multi.py.

## Comparators and estimates

All choices use weighted forecast reconstruction loss. For every adaptive arm, comparators use the same packet length and direct or enumerative support representation. In an exact tie, a larger admissible prefix takes precedence. Each ordered sequence has 12 issue times. No policy uses a future reference to choose a prefix.

- fixed_1 through fixed_4 admit the specified number of low-frequency temporal modes.
- best_family chooses a single retrospective optimum over the whole evaluated family and group.
- other_family and other_issue10 choose one fixed prefix using the other family's original 32 trajectories. The former pools all 12 issues and the latter uses the original issue time 10 only.
- original_family and original_issue10 calibrate on the same family's original group and are reported only on the disjoint additional trajectories.
- leave_out minimizes the pooled loss over all other trajectories in the same family and group. leave_out_schedule is an additional exploratory variant that calibrates separately at each issue time.
- per_trajectory chooses the best constant prefix retrospectively for each complete trajectory. It is a hindsight benchmark.
- previous reuses the prefix selected for the immediately preceding forecast. past_best chooses the lowest cumulative coding loss over all earlier issues on the same trajectory. Both use m=4 to initialize at issue 5. A second comparison excludes initialization and evaluates only issues 6–16. Earlier forecasts and coding losses are available at the transmitter without waiting for reference fields.

comparisons.csv reports aggregate RMSEs and prefix agreement. intervals.csv reports contrasts for all metrics. Differences are adaptive minus the comparator. Positive percentage reductions indicate smaller errors under adaptation. Values are pooled over windows before the square root. Switches count changes of the selected prefix across adjacent issue times, with 11 transitions per trajectory. See switches.csv and selection_by_trajectory.csv. Intervals use 10,000 paired resamples of complete trajectories within each family and group with seed 20261213. These pointwise percentile intervals condition on the computed comparison policies. The additional sensitivity table reselected.csv recomputes best_family in each resample. No individual window is treated as an independent trajectory.

checks.json compares 1,920 original issue-10 packet measurements with v1.1.0 on the same grid, two coefficient-index representations and all budgets. The maximum absolute difference in the five recorded squared error metrics was below 4 × 10⁻¹² in the tested environment.
