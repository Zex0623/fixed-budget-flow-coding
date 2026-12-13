# Joint allocation of temporal modes and coefficient precision for fixed-length coding of short-horizon flow forecasts

This supplement contains the experiments added after [v1.1.0](https://github.com/Zex0623/fixed-budget-flow-coding/releases/tag/v1.1.0). The main comparisons in the earlier release retain their original meaning. These new comparisons are exploratory. Each forecast uses six observations and predicts four fields. The packet search uses only the forecast at the transmitter.

The accompanying analysis directory holds the additional single-parameter controls, paired wake and shear-flow results and the SPERR sensitivity analysis under matched sampling. Follow its README to check those results separately.

## Quick checks

Use 64-bit Python 3.12. The standard library suffices for the integrity check. NumPy and pandas suffice for the archived summary tables and the packet example. Run the following commands from the directory containing this README.

    python -B replay.py verify
    python -B replay.py tables --work ../recomputed
    python -B followup/model.py example.npz

The example is NS-SVS record 1129, issue 10. It reproduces the highlighted case in Figure 1, including a 256-bit header, 763-bit position rank, 128 ten-bit signed amplitudes and five zero bits. The input field and decoder use the frozen training normalization. The encoder and decoder share the grid dimensions, the orthonormal cosine basis and the square roots of the spatial weights. Only the 288-byte packet changes with the forecast.

## Full replay

Use the v1.1.0 ZIP included in the [v1.4.0 release attachment](https://github.com/Zex0623/fixed-budget-flow-coding/releases/download/v1.4.0/WindField_Code_Data_Results.zip) at prior/v1.1.0/WindField_Code_Data_Results.zip. Pass that inner file to --release. When working from the Overleaf supplement alone, use the identical [v1.1.0 archive](https://github.com/Zex0623/fixed-budget-flow-coding/releases/download/v1.1.0/WindField_Code_Data_Results.zip). Its SHA-256 is e2645cccceaf1864c9df5e88f4b83c44aec2ffe9f6b26a7e4292598cc1c4839a. No additional input downloads are needed. Use a separate writable directory with sufficient space for extracted arrays, working files and plots. The script keeps the packaged measurements intact.

    python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
    python -m pip install numpy==2.5.3 scipy==1.18.1 pandas==3.0.6 h5py==3.16.0 matplotlib==3.11.2 threadpoolctl psutil
    python -B replay.py full --release PATH_TO_V1_1_0_ZIP --work ../recomputed

For ZFP, SZ3 and SPERR, install the additional packages listed in scientific/requirements.txt. Add --scientific to the full command. The original Windows CPU environment and external filter versions are specified in the component READMEs. For timing, follow timing/README.md with the generated raw/ directory as the multi input directory. CPU affinity must refer to a logical processor available on the host. Timing values are machine-dependent. Use Python with assertions enabled.

## Location of the evidence

- followup/model.py exposes FlowPacketCodec. The transform, direct and enumerative reference methods and the joint quantizer are in followup/adaptive_codec.py, enum_codec.py and precision.py. The design and parameter grid are recorded in design.json. Runtime decisions use only normalized forecasts. The log-spaced amplitudes use a scale shared within each temporal mode. The binary16 option is retained. Rank bits are followed immediately by amplitude bits. Equal distortion need not identify a unique bitstream.
- followup/check_sampling.py and sampling_controls.csv give the six-cell transfer and leave-one-trajectory-out checks in Section 4.3. Here and in followup/results/contrasts.csv, positive gain denotes a reduction relative to the named reference. The column change is joint minus reference in physical units. In the scientific paired tables negative differences favor the joint method.
- multi/ contains the repeated-issue protocol, the original sampling identifiers, the 34,560 direct and enumerative control packet records, switching counts and Table 4 results. Files in crops/ can be used in place of network requests. Set the component variable WORK to a writable folder containing those four arrays.
- followup/results/ contains measurements, paired effects and coefficient counts for the joint precision experiment (Tables 5 and 6). The source, external and poseidon cohorts are the 468, 1,302 and 384 original study windows from v1.1.0. The repeated-issue files original and additional cover 768 and 384 windows. The original set shares 64 windows with poseidon. Do not pool the studies or count each window as an independent trajectory. The joint search, adaptive binary16, fixed eight-bit, fixed four-mode and individual combinations can share a transmitted packet. Repeated entries are method comparisons, not additional samples.
- followup/results/seed_summary.csv reports the three fitted predictors with the new packet and the seed-11 advection and persistence controls. Table E.7 uses adaptive/results/effects.csv from v1.1.0, selecting full_adaptive versus full_m4 at 288 bytes. Table E.8 uses scientific/results/heldout_summary.csv and heldout_paired.csv. Table E.9 uses timing/timing_summary.csv.
- The figure script requires the complete additional.npz from the full replay. The smaller example.npz is intended for model.py. The prior adaptive folder in the paper archive uses its original figure file names. Figure 11 of v1.1.0 now appears as Figure 8, Figure 10 as Figure 11, and Figures 8 and 9 as Figures 9 and 10.
- Multi-window loss columns contain squared errors. Reports take square roots after averaging. The two Navier--Stokes families use thousandths of native velocity and length units. Atmospheric and experimental units follow the paper. The calibrated rows use only the original trajectories to set the choices for additional trajectories. The intervals are conditional on these choices. See the scripts and protocol files for the resampling units.

## Data credits

The cropped Poseidon records and the example are supplied for noncommercial use under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Credit the Computational and Applied Mathematics Laboratory, ETH Zurich, the [NS-BB](https://huggingface.co/datasets/camlab-ethz/NS-BB) and [NS-SVS](https://huggingface.co/datasets/camlab-ethz/NS-SVS) contributors and Herde, Raonić, Rohner, Käppeli, Molinaro, de Bézenac and Mishra, [Poseidon: Efficient Foundation Models for PDEs](https://doi.org/10.52202/079017-2311), NeurIPS 2024. Processing selected the two velocity components of 96 trajectories, changed the spatial axis order and subsampled central crops at fixed stride. The example also includes derived forecasts and normalization. Sampling, file revisions and transformations are documented in multi/. The original archives and their creators retain their respective rights. For all other data see DATA_SOURCES.md in v1.1.0.
