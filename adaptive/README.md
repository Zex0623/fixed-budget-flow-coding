# Adaptive temporal allocation for fixed-length flow forecasts

This is a research extension to the [v1.0.2 release](https://github.com/Zex0623/fixed-budget-flow-coding/releases/tag/v1.0.2). It adds code, protocols, matched measurements and results for the revised manuscript, including Section 3.7, Section 4.1.7, Sections 4.8–4.9 and Appendix E. The v1.0.2 archive supplies the original forecasts, fitted models, control methods and data. The extension is distributed with the manuscript source. The two Poseidon families are evaluated under the sampling plan in fresh/protocol.json. Files in this directory are independent of LaTeX compilation.

## Reading results

- results/summary.csv gives root-mean-square errors (RMSEs). Squared errors are averaged over a cohort before the square root. Weighted coding RMSE divides by the sum of the spatial weights over the same entries. Coding uses the uncompressed forecast. Total velocity, displacement, absolute position and region-of-interest (ROI) velocity use the subsequent reference.
- results/effects.csv gives arm minus reference and percent change relative to reference with paired, pointwise 95% percentile intervals. These are descriptive contrasts. Analysis groups are 30 s blocks in AWESCO, 20 min in PALM, 5 s in the original wake, whole sequences within each Reynolds number for the new cylinder, 1 s blocks within each airfoil recording, trajectories within each shear Reynolds number and entire trajectories within each separate Poseidon family.
- results/diagnostic.csv includes class counts for the original 0.515 cutoff in rule16. Positive windows have mean-only domain coding RMSE at least 1.05 times joint RMSE. The spatial stride also changes the physical extent. rulecompact repeats this diagnostic after changing the direct widths. selected.csv gives counts of admitted modes and bit masks. decomposition.csv reports changes in mean squared errors (MSEs). scale.csv checks the unit conversion in the shear trajectories.
- The six compressed tables in results/ give paired window measurements, including 104,238 actual packets and 8,898 uncompressed comparisons. Each file ending in _rank contains only enumerative indices. Use Python gzip or pandas.read_csv. The time index of a row is recovered from its flow and window key in v1.0.2 or fresh/baseline_windows.csv. Original windows use test_index within each forecast collection. Columns weighted through lead4 are squared errors apart from score. Three-dimensional cases omit planar centroid metrics. In the main study units are m/s in the atmosphere, mm/s and mm in laboratory flows, and thousandths of the respective native units for simulations of shear and Poseidon. Per-window and decomposition columns therefore use squares of those units.
- The predictors are full (frozen fit with correction for laboratory transfer), static (same model with correction off), persist (latest observed frame), adv (frozen advection) and mix (historical one-step advection reliability). alpha is a coefficient obtained from the observed frames only. The correction uses the archived settings for the original atmospheric fits.
- mean16 and joint16 are the published 16-bit index controls. m1 through m4 allow the first 1–4 temporal modes with compact fixed-width indices. adaptive chooses among them. subset admits all eight sets containing the constant mode. e1 through e4 and enum are the respective enumerative controls and adaptive search. The enumerative analysis, the reliability adjustment and the retrospective best fixed modes are exploratory. The primary contrast on the two additional families is adaptive against m4 at 288 bytes. Seed sensitivity uses fitted checkpoints 11, 29 and 47 and overlaps the principal experiment.
- codec/ contains packet encoders, decoders, independent numerical verification and CPU timing records. Its README gives commands, capacities and protocol details. seeds/README.md and fresh/README.md describe model checks and exact source revisions. The figure scripts produce Figures 10 and 11, with the original plotted data in CSV format.

## Execution

Python 3.12.16 on CPU was used with NumPy 2.5.3, SciPy 1.18.1, PyTorch 2.14.1+cpu, pandas 3.0.6, h5py 3.16.0 and Matplotlib 3.11.2. Set temporary and cache locations to a writable working drive before execution. The original v1.0.2 archive has SHA-256 c2317f2c86601f3a80c7c987cf0e78e24e38f004fd265b26023fe661cc1fa7e2.

For a statistical check with no downloads, run the following in this directory. The commands regenerate tables and figures from the packaged measurements.

    python -B analyse.py
    python -B figure/figure10.py
    python -B figure/figure11.py

For inference, set ARCHIVE to WindField_Code_Data_Results.zip from v1.0.2. The original cohort alone can be checked without external downloads.

    python -B run.py ARCHIVE --part original
    python -B run.py ARCHIVE --part original --rank

To rerun all cohorts, obtain the two Caltech arrays re242.npy and re650.npy using validation/fetch_caltech_piv.py from the original release. PIV_DIR denotes their directory. OTHER_DIR contains Airfoil2D.zip, well_shear_re10000.npz and well_shear_re500000.npz from the original airfoil_and_shear_validation instructions. For the two additional datasets use the pinned range fetch and export below. The scripts retrieve selected portions of the final shards, not complete collections. The original sources remain subject to their respective terms. Poseidon NS-BB and NS-SVS are provided by the ETH Zurich Computational and Applied Mathematics Laboratory under CC BY-NC 4.0.

    python -B fresh/fetch_poseidon.py
    python -B fresh/export_poseidon.py --release ARCHIVE
    python -B fresh/old_baselines.py --release ARCHIVE
    python -B run.py ARCHIVE --piv PIV_DIR --other OTHER_DIR
    python -B run.py ARCHIVE --piv PIV_DIR --other OTHER_DIR --rank
    python -B run.py ARCHIVE --part scale --other OTHER_DIR
    python -B analyse.py
    python -B seeds/run_seeds.py ARCHIVE --piv PIV_DIR --other OTHER_DIR
    python -B figure/figure10.py
    python -B figure/figure11.py

Substitute actual paths for the uppercase arguments. No training is needed. A local precomputed poseidon.npz, if available, can be supplied via --fresh to run.py and seeds/run_seeds.py. Input paths can be absolute. Results go to the corresponding results directories. Use --scratch for temporary model extraction. The paper archive includes checksums, code and measurements and omits cached source data and training checkpoints. Use SHA256SUMS.txt to check the delivered extension before regeneration. Timing runs and gzip file timestamps can differ between runs.
