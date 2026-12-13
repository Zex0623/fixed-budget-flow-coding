# Four-step compact DCT packets

This directory contains the codec, validation checks and measured CPU times. The deployment routine only receives a normalized four-lead velocity forecast, common shape and spatial weights, and a length in bytes. The same positive spatial weights are used at every lead. The two ends share fixed normalization and axis conventions.

## Running the checks

Use Python 3.12 with NumPy and SciPy. The recorded tests used Python 3.12.16, NumPy 2.5.3 and SciPy 1.18.1. The codec itself only needs NumPy. Pass the origin archive from [release v1.0.2](https://github.com/Zex0623/fixed-budget-flow-coding/releases/tag/v1.0.2).

```bash
python check_codec.py WindField_Code_Data_Results.zip --dest output
python check_scoring_cost.py WindField_Code_Data_Results.zip --dest output/score_timing
```

The checks open the archive read-only. They verify SHA-256 hashes of all frozen forecast arrays. Data loading and model inference are outside the timing loop. The output directory can be changed. Running the first script with `--task verify` or `--task time` isolates verification or timing.

```python
from adaptive_codec import AdaptiveCodec

codec = AdaptiveCodec(forecast.shape, root_weight)
packet = codec.encode(forecast, 288, "adaptive")
estimate = codec.decode(packet)
choices = codec.info(packet)
```

## Rate constraint and support search

The normalized input has dimensions (4, channels, spatial axes). Each frame has N scalar entries. The coefficients come from an orthonormal DCT-II along time and each spatial axis, applied after pointwise multiplication by the square root of the spatial weight. Transform coefficients use float32. The compact search rounds each coefficient c to the nearest binary16 value q and computes 2cq − q² in float64. All amplitudes must be finite.

A mask opens m of the four temporal modes. Each mask uses b = ceil(log₂(mN)) bits per local position. For a packet of B bytes it admits K = floor(8(B − 32)/(16 + b)) entries. The encoder ranks the quantized reductions and chooses the mask with the largest sum of its top K reductions. At equal summed reductions it favors larger m, then the lower mask. Tied coefficients favor the smaller index. The search uses one four-step transform. A shortlist with the leading maximum K items in each mode suffices for every allowed mask, since a lower-ranked entry already has that many predecessors in its own mode. A larger nested prefix dominates a shorter one when both have the same index width. This argument concerns the weighted distortion of a fixed forecast under the specified quantizer.

| Arm | Allowed temporal modes |
|---|---|
| mean16 | Original WCC1 temporal mean, 16-bit index |
| joint16 | Original WCC1 full transform, 16-bit index |
| m1 through m4 | Fixed prefixes, compact index |
| adaptive | Best of the four prefixes, compact index |
| subset | Best of all eight masks containing the constant mode, exploratory |

The original WCC1 controls reproduce their original floating-point arithmetic, including the temporal average before the spatial DCT for mean16. In m1 the constant plane is taken from the joint transform. This avoids a second transform for adaptive selection.

## Compact WAC1 packet

All multibyte integers and binary16 values use little-endian order. A fixed four-bit temporal mask fits within the existing 32-byte frame. Its set bit positions are the active temporal modes in ascending order, starting with bit 0 for the temporal mean.

| Offset in bytes | Width | Field |
|---|---|---|
| 0 | 4 | WAC1 marker |
| 4 | 1 | Version 1 |
| 5 | 1 | Index width b |
| 6 | 2 | Forecast horizon 4 |
| 8 | 2 | Number of entries K |
| 10 | 2 | Temporal mask |
| 12 | 4 | Payload bytes before packet padding |
| 16 | 4 | Identifier of common shape and spatial weights |
| 20 | 12 | Reserved zeros |

The payload begins with K local indices in strictly increasing order. Each index occupies b consecutive bits, least significant bit first. Unused high bits of the last index byte are zero. The K amplitudes follow as an array of binary16 values in the same order. Trailing bytes are zero. For local index i, the temporal mode is the element at offset floor(i/N) of the ordered active set. Its within-mode offset is i modulo N, with the last spatial axis contiguous. The decoder checks framing, common configuration, index order, finite amplitudes and zero padding. It reverses the spatial and temporal transforms and divides by the square-root weight. Known zero temporal planes at the end of a prefix need no inverse spatial transform. A 32-bit configuration identifier checks configuration compatibility.

## Verification and timing output

- `codec_protocol.json` records the fixed comparisons and timing plan before the new trajectory evaluation.
- `codec_verification.csv` lists packet hashes, support widths, entries, padding bits, normalized weighted mean square errors and maximum independent inverse deviations. `codec_verification.json` summarizes validation. The independent inverse uses scalar bit extraction, Python's binary16 unpacking and the SciPy inverse transform. A separate exhaustive mask evaluation sorts every candidate coefficient. The script also checks nonprefix selection, deterministic ties, malformed packets and nonfinite coefficients.
- `codec_timing_windows.csv` contains the individual microsecond measurements. `codec_timing.csv` reports quartiles and medians. `codec_host.json` records the execution environment. Each arm has two warm-up operations at each budget and three measured rounds on evenly spaced forecasts, with randomized order and one numerical worker. Encode timing includes the transform, support and mask selection, quantization and packet assembly. Decode timing includes validation, unpacking and reconstruction. Round-trip measurements exclude network, storage and forecast time. Medians of sums need not equal sums of medians.
- `cutoff_timing/` contains a separate interleaved timing run. Compare methods within that run. The cutoff16 and cutoff_compact arms construct and decode the mean packet, evaluate the weighted temporal variance divided by the weighted mean-packet error, and construct a joint packet only when the score reaches 0.515. The dual16 arm constructs and decodes both 16-bit controls, directly checking whether the mean coding RMSE is at least 1.05 times the joint value. These comparisons are diagnostic. Timing values depend on hardware and concurrent workload.


## Exploratory enumerative support representation

The WAE1 variant in `enum_codec.py` uses the same 32-byte framing budget and the same binary16 amplitude field. The method replaces the individual indices by one fixed-width integer for each support. With n = mN candidate positions, the encoder selects the largest k satisfying

    16 k + ceil(log2(binomial(n, k))) <= 8 (B - 32).

All binomial coefficients and rank widths use exact integer arithmetic. For k increasing zero-based positions x₁, …, xₖ, the rank in colexicographic order is the sum of binomial(xⱼ, j) over j = 1, …, k. Valid ranks run from zero to binomial(n, k) − 1. WAE1 uses zero for the byte at offset 5 and recovers the rank width from the active prefix, k and grid shape. The rank occupies whole little-endian bytes with zero high padding, followed by amplitudes in increasing position order. A decoder validates the rank and then recovers the last position using the largest integer t for which binomial(t, k) does not exceed the residual rank. It subtracts that binomial coefficient and continues with k − 1. A geometric-mean estimate accelerates the search. Integer comparisons determine each recovered position.

Fixed temporal prefixes e1, e2, e3 and e4 provide four controls for the adaptive enumerative search, `enum`. The endpoint and shortlist arguments for fixed-width prefix search also hold for these length-dependent capacities. The support width is minimal for a fixed-length lossless index of any k-subset of n positions. Other packet designs could use adaptive amplitudes or restrict the available support patterns.

| Values per frame | Packet length in bytes | e1 | e2 | e3 | e4 |
|---|---:|---:|---:|---:|---:|
| 9,216 | 160 | 40 | 39 | 38 | 37 |
| 9,216 | 288 | 84 | 81 | 79 | 77 |
| 9,216 | 544 | 177 | 169 | 165 | 162 |
| 1,536 | 160 | 45 | 43 | 42 | 41 |
| 1,536 | 288 | 95 | 91 | 88 | 87 |
| 1,536 | 544 | 202 | 191 | 186 | 182 |

```bash
python check_enum.py WindField_Code_Data_Results.zip --dest output/enum_timing
```

The recorded results in `enum_timing/` include an independent integer-bisection and SciPy inverse check, exhaustive small-support tests, random and boundary checks on the study grids, and rejection of invalid ranks. The timing run interleaves m4, adaptive, e4 and enum with the same windows and measurement procedure. Use estimates from this run for direct comparisons among all four arms.
