# Independent packet checks and single-thread CPU timings

## Inputs and reproduction

Use Python 3.11 or later with NumPy, SciPy and threadpoolctl. Pinning to one logical CPU also uses psutil. Run with assertions enabled. Generate the additional-trajectory forecasts and both original-trajectory loss files first. The scripts accept absolute paths.

```text
python -B verify_packets.py --multi /path/to/multi --followup /path/to/followup --packets /path/to/original_packets.csv.gz --joint-packets /path/to/original.csv.gz --out /path/to/checks
python -B benchmark_packets.py --multi /path/to/multi --followup /path/to/followup --packets /path/to/original_packets.csv.gz --joint-packets /path/to/original.csv.gz --out /path/to/checks --core 6 --warmups 2 --repeats 7 --seed 20261213
python -B reconcile_packets.py --multi /path/to/multi --direct /path/to/additional_packets.csv.gz --joint /path/to/followup/results/additional.csv.gz --out /path/to/checks
```

The multi directory contains additional.npz. The followup directory contains adaptive_codec.py, enum_codec.py and precision.py. The two training tables are derived from the original direct-index and joint-search loss files. Each family and budget uses the smallest mean weighted coding MSE over the original 32 trajectories, IDs 1145–1176, at all 12 issue indices 5–16. Exact ties select the larger prefix and then the larger precision. The tested inputs are the 16 additional trajectories per family, IDs 1129–1144 in NS-BB and NS-SVS. Every test uses the seed-11 forecast issued at index 10, temporal stride 1 and spatial stride 2. The four-lead velocity arrays have shape (4, 2, 24, 32). Table fitting and measurement use disjoint trajectories.

The six methods are a direct four-mode binary16 packet (direct4), a direct binary16 packet with the fitted prefix (direct_table), adaptive direct binary16 (direct_adaptive), adaptive enumerative binary16 (enum16), a fitted enumerative prefix and precision (joint_table), and the full enumerative search over four prefixes and five amplitude widths (joint). The fixed-pair implementation evaluates one configuration. It computes only the required spatial transforms, quantizes at one width and calls the same packet serializer as the joint search.

## Verification

The 32 fields and three budgets yield 96 paired tests. Each checks all 20 joint configurations, the six individually encoded packets and their reconstructions. The parser reads the 32-byte header and the little-endian bit stream directly. It checks header fields, the transform tag, scales, support and amplitude lengths, index ordering, the bit budget, reserved bytes and all padding. The independent capacity calculation enumerates all cardinalities up to the amplitude-only limit using an exact binomial recurrence. An integer bisection inverts the support rank. The WAP1 amplitude stream starts immediately after the rank. In WAE1 the first amplitude starts on the next byte boundary.

The optimization check uses the encoder's float32 transform coefficients so that both methods rank identical input numbers. A separate double-precision SciPy orthonormal DCT-II verifies these coefficients. For each width, the reference search quantizes every coefficient, compares both neighbouring logarithmic reproduction values when applicable and sorts the complete prefix by the reduction in squared error. Gains computed by subtracting squared residuals and gains computed by the production formula may differ at rounding precision. Each comparison uses a tolerance of 1e-12 times the larger of one and the absolute reference score. For every individual decoded packet, a double-precision inverse transform reconstructs all four temporal planes from the independently parsed coefficients. The transform checks use relative tolerance 2e-5 and absolute tolerance 5e-5 in normalized units.

The weighted MSE field in audit_packets.csv.gz is measured in normalized model coordinates, with weights divided by their spatial mean. It checks the codec and does not include the trajectory-specific physical conversion. The comparison chain allows a relative tolerance of 2e-5 and an absolute tolerance of 1e-10 for float32 reconstruction. The batch and single-budget packet identity checks apply to these tested fields. Equal-gain support ties can admit distinct packets with the same distortion.

- audit.json records input and source hashes, fitted choices, check counts, largest residuals and selected configurations.
- capacities.csv accounts for every bit in the three packet formats, including the header and padding.
- audit_packets.csv.gz records packet hashes, reconstruction checks and normalized weighted MSE for every measured field and arm.

## Timing design

The CPU test limits numerical libraries to one thread. The recorded run uses logical CPU 6. Omit the core flag or select an available core on other machines. All 576 field–budget–method combinations run once in each of two warm-up passes and seven measured passes. Each pass uses a fresh random permutation generated from seed 20261213. Inputs and codec objects are in memory before timing starts. Timing starts immediately before encoding and stops after decoding the resulting bytes. Lookup and adaptive selection are included. Forecast generation, data loading, table fitting, codec construction, packet checks and file writing are outside the timed region. Python's cyclic garbage collector is disabled during the passes. Each measured packet is compared with its warm-up counterpart after timing.

The summary reports the median and interquartile range across all field–pass observations, grouped by family and pooled across the two families. A pooled method–budget cell contains 224 observations from 32 fields. These repeats characterize execution time on the recorded machine. The total is the median of individual round-trip times. Component medians need not sum to this number.

- timing.json records the processor, numerical thread counts, software versions, seed and measurement settings.
- timing_raw.csv.gz stores elapsed nanoseconds, randomized positions, packet parameters and hashes.
- timing_summary.csv reports latency in milliseconds.

## Cross-check against the experimental records

The final command checks the SHA-256 digest of every timed packet against the independent audit. It also converts the normalized MSE back to the study scale by multiplying by the square of 1000 times the model scale divided by the trajectory reference speed. Matching uses the family, trajectory, issue, budget and method. The reconciliation checks the selected prefix, amplitude width, support size and converted MSE against the direct and precision-search loss files. The output is reconciliation.json.
