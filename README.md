# Adaptive allocation of spatial and temporal modes for transmitting short-horizon flow forecasts in fixed-length packets

[Release v1.1.0](https://github.com/Zex0623/fixed-budget-flow-coding/releases/tag/v1.1.0) · [Complete reproduction archive](https://github.com/Zex0623/fixed-budget-flow-coding/releases/download/v1.1.0/WindField_Code_Data_Results.zip)

Download the named release attachment and extract it once. Keep the ZIP inside `base/` intact. GitHub's automatic source archives omit the experimental inputs and model files. The release attachment contains the study inputs, not the entire source data collections. See [DATA_SOURCES.md](DATA_SOURCES.md) for attribution, modifications and license terms. The Poseidon data subsets are covered by CC BY-NC 4.0 and are for noncommercial use only.

## Reproduce the paper

Use 64-bit Python 3.12 on a CPU. From the extracted directory, first verify every packaged file. This step uses only the Python standard library.

```text
python -B reproduce.py verify
```

Install the packages in a clean environment. For a CPU-only installation, install the CPU build of PyTorch first. The commands below reproduce the analyses without fetching external datasets. Use normal Python mode so that the numerical assertions remain active.

```text
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -B reproduce.py tables
python -B reproduce.py full
python -B planning/replay.py
```

- **tables** reads the six archived measurement tables, recomputes the summary, paired contrasts, classification, decomposition and mode selection, and redraws Figures 10 and 11. The script checks the data behind the figures.
- **full** recomputes the packet and seed experiments, checks the shear-flow unit conversion, then performs the table and figure checks. It reads the frozen original predictions and the Poseidon evaluation arrays. It regenerates forecasts for the original three external validation cases and, in the seed study, for all five transferred cases. It does not train the models again.
- **planning/replay.py** runs the fixed-candidate simulations in Appendix B. Use `python -B planning/replay.py --summary-only` for the statistics from the individual case records.

The first two commands that perform analyses write to `rerun/adaptive/`. Set `--work PATH` to choose another working directory. Planning uses its own scratch directory configurable with `--scratch PATH`. Keep reference files intact. The replay checks ordered records and numerical columns with relative tolerance 2e-5 and absolute tolerance 2e-9. The file verifier uses SHA-256. Runtime measurements can vary with hardware and are documented separately in `adaptive/codec/README.md`.

## Contents and interpretation

| Location | Contents |
| --- | --- |
| `base/WindField_Code_Data_Results.zip` | Byte-identical v1.0.2 archive with the forecasting code, training configurations, processed AWESCO, PALM and cylinder-wake inputs, fitted checkpoints, fixed-budget controls, external protocols and baseline results |
| `inputs/` | Two Caltech cylinder arrays, the original NACA 0018 data archive and two shear-flow subsets. Their provenance records are inside the base archive under `validation/input/` and `airfoil_and_shear_validation/input/` |
| `adaptive/codec/` | Fixed-width and enumerative bitstreams, decoders, numerical checks, capacity and timing records |
| `adaptive/fresh/` | Poseidon NS-BB and NS-SVS processed windows, source revisions, fetch and forecast scripts, and original controls |
| `adaptive/results/` | Measurements and analyses from 2,154 forecast windows. The 104,238 packets at 160, 288 and 544 bytes exclude 8,898 uncompressed comparisons |
| `adaptive/seeds/` | Sensitivity to seeds 11, 29 and 47 at 288 bytes. Of 30,348 encoded packets, 10,116 overlap the principal comparison |
| `adaptive/figure/` | Plotting code and source tables for Figures 10 and 11 |
| `planning/` | Five-way forecast comparison, additional fitted models and case records for Table B.1 |

The archived predictor takes six observed fields and forecasts the next four. The adaptive coder allocates bytes across spatial coefficients and temporal modes for each forecast. Its encoding objective uses that forecast. Velocity and vorticity-centroid errors against subsequent reference fields are separate endpoints. Inference on external data uses frozen fitted parameters. The enumerative search and planning experiment are separate analyses.

## Earlier controls and optional retraining

For the original experiments extract a **working copy** of the inner ZIP into a separate directory. Its README describes the earlier statistical comparisons and the original download procedures. Install its additional requirements for ZFP and SZ3. For an offline replay of the external validation, place the two `re*.npy` files under `validation/input/` and the three other files from `inputs/` under `airfoil_and_shear_validation/input/` in that working copy. Skip the download steps. The base archive SHA-256 is `c2317f2c86601f3a80c7c987cf0e78e24e38f004fd265b26023fe661cc1fa7e2`.

To train again, use a fresh copy of the inner archive, set a new output directory in each configuration (`run_dir`) and run from that extracted root. The supplied data manifests define the splits. The reported comparisons are tied to the supplied checkpoints. Retraining may vary by numerical environment.

```text
python -B -m windlab suite --config configs/awesco_primary.json --device cpu
python -B -m windlab suite --config configs/palm_supplement.json --device cpu
python -B -m windlab suite --config configs/piv_primary.json --device cpu
```

For the original Poseidon inputs, the retrieval and export steps in `adaptive/fresh/README.md` fetch pinned ranges. These steps are optional for this release. In component READMEs, ARCHIVE or RELEASE means the **inner** v1.0.2 ZIP. Both PIV_DIR and OTHER_DIR can point to the included `inputs/` directory. Run the low-level scripts on a working copy if regenerating their reference outputs in place.
