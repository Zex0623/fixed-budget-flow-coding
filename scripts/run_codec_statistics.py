"""Paired uncertainty for the fixed-forecast and matched-predictor study."""
from __future__ import annotations

import csv
from collections import defaultdict
from itertools import product
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from windlab import runtime

import numpy as np

STUDY = runtime.ROOT / "study/20261123"
RESULTS = runtime.ROOT / "results/recomputed"
GROUPS = {
    "awesco_c0": (43, 30.0, 1.0),
    "awesco_c1": (43, 30.0, 1.0),
    "awesco_c2": (43, 30.0, 1.0),
    "palm_1d_lsm": (28, 1200.0, 1.0),
    "piv_cylinder_same_acquisition": (311, 5.0, 1000.0),
}
CASES = ("awesco", "external_les", "piv")
WINDOW_FIELDS = ("group_id", "case_id", "start_index", "forecast_time")
RATES = (160, 288, 544)
ENDPOINTS = tuple(f"{stage}_{region}_mse"
                  for stage, region in product(("coding", "total"), ("global", "roi")))
JOINT = "joint_roi_dct"
BOOTSTRAPS = 10000
SIGN_DRAWS = 32768
RANDOM_SEED = 20261126


def window_key(row):
    return tuple(row[key] for key in WINDOW_FIELDS)


def pooled_rmse(rows, metric):
    return math.sqrt(math.fsum(r[metric] for r in rows) / len(rows))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        columns = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def paired(method, baseline, metric, seconds, *, test=False):
    matched = {window_key(row): row for row in baseline}
    left = {window_key(row): row for row in method}
    if len(left) != len(method) or len(matched) != len(baseline) or left.keys() != matched.keys():
        raise ValueError("A paired result requires one record per shared forecast issue.")
    blocks = defaultdict(list)
    for key in sorted(left):
        row, ref = left[key], matched[key]
        block = (row["case_id"], math.floor((row["forecast_time"] + 1e-9) / seconds))
        blocks[block].append((row[metric], ref[metric]))
    values = np.array([np.sum(rows, axis=0) for rows in blocks.values()])
    counts = np.array([len(rows) for rows in blocks.values()])
    score = np.sqrt(values.sum(axis=0) / counts.sum())
    result = {
        "windows": len(method), "blocks": len(counts), "block_seconds": seconds,
        "method_rmse": float(score[0]), "reference_rmse": float(score[1]),
        "difference": float(score[0] - score[1]),
        "relative_pct": float(100 * (score[0] / score[1] - 1)) if score[1] else None,
        "ci95_low": None, "ci95_high": None, "p": None,
    }
    if len(counts) < 4:
        return result
    rng = np.random.default_rng(RANDOM_SEED)
    index = rng.integers(len(counts), size=(BOOTSTRAPS, len(counts)))
    errors = np.sqrt(values[index].sum(axis=1) / counts[index].sum(axis=1, keepdims=True))
    result["ci95_low"], result["ci95_high"] = np.quantile(errors[:, 0] - errors[:, 1], [.025, .975]).tolist()
    if test:
        # Equality of pooled RMSE is equivalent to zero paired pooled MSE difference.
        delta = values[:, 0] - values[:, 1]
        tolerance = np.spacing(np.abs(delta).sum()) * 32
        observed = abs(delta.sum()) - tolerance
        if len(counts) <= 15:
            masks = np.arange(1 << len(counts), dtype=np.uint32)[:, None]
            signs = 1 - 2 * ((masks >> np.arange(len(counts))) & 1).astype(np.int8)
            result["p"] = float(np.mean(np.abs(signs @ delta) >= observed))
        else:
            signs = (2 * rng.integers(2, size=(SIGN_DRAWS, len(counts)), dtype=np.int8)) - 1
            result["p"] = float((1 + np.count_nonzero(np.abs(signs @ delta) >= observed)) / (SIGN_DRAWS + 1))
    return result


def holm(rows):
    families = defaultdict(list)
    for row in rows:
        row["p_holm"] = None
        if row["p"] is not None:
            families[row["family"]].append(row)
    for members in families.values():
        ordered = sorted(members, key=lambda record: record["p"])
        adjusted = 0.0
        for index, row in enumerate(ordered):
            adjusted = min(1.0, max(adjusted, (len(ordered) - index) * row["p"]))
            row["p_holm"] = adjusted
            row["family_size"] = len(ordered)


def control_rows():
    buckets = defaultdict(list)
    for case in CASES:
        path = STUDY / "supplement" / case / "window_metrics.json"
        for row in runtime.read_json(path):
            buckets[row["group_id"], row["wire_bytes"], row["codec"]].append(row)
    for group in GROUPS:
        path = STUDY / "temporal_controls" / group / "window_metrics.json"
        for row in runtime.read_json(path):
            if row["method"] in ("temporal_pod", "temporal_mean"):
                buckets[group, row["wire_bytes"], row["method"]].append(row)
    science = STUDY.parent / "20261125/scientific_codecs/window_metrics.json"
    for row in runtime.read_json(science):
        if row["codec"].startswith(("zfp_", "sz3_")):
            buckets[row["group_id"], row["wire_bytes"], row["codec"]].append(row)
    for row in runtime.read_json(RESULTS / "headerless_zfp_windows.json"):
        buckets[row["group_id"], row["wire_bytes"], row["codec"]].append(row)
    return buckets


def analyze(buckets):
    matrix, comparisons = [], []
    for (group, rate, codec), sample in sorted(buckets.items()):
        windows, seconds, scale = GROUPS[group]
        baseline = sorted(buckets[group, rate, JOINT], key=window_key)
        sample = sorted(sample, key=window_key)
        if len(sample) != windows or [window_key(x) for x in baseline] != [window_key(x) for x in sample]:
            raise ValueError(f"Unexpected coverage or pairing for {(group, rate, codec)}")
        retained = [row for row in sample if row.get("fits", True)]
        common = {window_key(row) for row in retained}
        paired_baseline = [row for row in baseline if window_key(row) in common]
        summary = {"group": group, "wire_bytes": rate, "codec": codec,
                   "windows": windows, "fits": len(retained), "failed": windows - len(retained),
                   "velocity_unit": "mm/s" if scale != 1 else "m/s"}
        for metric in ENDPOINTS:
            stem = metric.replace("_mse", "_rmse")
            summary[stem] = pooled_rmse(retained, metric) * scale if retained else None
            summary["paired_joint_" + stem] = pooled_rmse(paired_baseline, metric) * scale if retained else None
        matrix.append(summary)
        if codec == JOINT or not retained:
            continue
        if codec.startswith(("zfp_", "sz3_")):
            family = "headerless_zfp" if codec == "zfp_headerless_weighted" else "framed_science_codecs"
        else:
            family = "transform_codecs"
        for metric in ENDPOINTS:
            # Only domain coding RMSE belongs to the multiple-comparison test families.
            for duration in (seconds * 2/3, seconds, seconds * 1.5):
                result = paired(retained, paired_baseline, metric, duration,
                                test=duration == seconds and metric == ENDPOINTS[0])
                for key in ("method_rmse", "reference_rmse", "difference", "ci95_low", "ci95_high"):
                    if result[key] is not None:
                        result[key] *= scale
                comparisons.append({
                    "group": group, "wire_bytes": rate, "codec": codec, "reference": JOINT,
                    "family": family, "endpoint": metric.replace("_mse", "_rmse"),
                    "default_block": duration == seconds, "velocity_unit": summary["velocity_unit"],
                    **result,
                })
    holm(comparisons)
    write_csv(RESULTS / "rate_error_matrix.csv", matrix)
    write_csv(RESULTS / "paired_effects.csv", comparisons)
    return matrix, comparisons


def main():
    matrix, comparisons = analyze(control_rows())
    runtime.write_json(RESULTS / "statistics_summary.json", {
        "window_count": sum(item[0] for item in GROUPS.values()),
        "cohorts": GROUPS,
        "intervals": "Pointwise conditional percentile intervals for the paired pooled-RMSE difference. "
                     "Contiguous issue-time blocks are sampled jointly within each cohort.",
        "tests": "Two-sided block sign-flip of summed paired MSE differences. Exact up to 15 blocks, "
                 "otherwise 32768 random sign draws. Holm correction of domain coding RMSE at the "
                 "primary block lengths, across all group-rate-method contrasts within each codec family. "
                 "The tests require approximate block-level sign exchangeability and are exploratory.",
        "bootstrap_draws": BOOTSTRAPS, "monte_carlo_sign_draws": SIGN_DRAWS, "rng_seed": RANDOM_SEED,
        "matrix": matrix, "paired_effects": comparisons,
    })
    print(f"Calculated {len(matrix)} rate/method cells and {len(comparisons)} paired effects.")


if __name__ == "__main__":
    main()

