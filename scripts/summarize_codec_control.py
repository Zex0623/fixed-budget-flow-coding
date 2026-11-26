#!/usr/bin/env python3
"""Reconcile the fixed-input results and compute paired time-block intervals."""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from windlab import runtime

runtime.configure()
import numpy as np

from run_codec_control import OUT, STUDY, BUDGETS
from windlab.codec_control import SPARSE_ENTRY
from windlab.data import WindData
from windlab.engine import _window_sets


def bootstrap(rows, method, reference, target, seconds):
    """Resample time blocks, with the same sampled blocks for both methods."""
    left = {(r["case_id"], r["start_index"]): r for r in rows[method]}
    right = {(r["case_id"], r["start_index"]): r for r in rows[reference]}
    if set(left) != set(right) or len(left) != len(rows[method]) or len(right) != len(rows[reference]):
        raise ValueError("Paired uncertainty requires one-to-one complete window matches.")
    blocks = defaultdict(list)
    for key, a in left.items():
        b = right[key]
        if not math.isclose(a["forecast_time"], b["forecast_time"], abs_tol=1e-8):
            raise ValueError("Paired windows have different release times.")
        block = (key[0], math.floor((a["forecast_time"] + 1e-9) / seconds))
        blocks[block].append([a[target], b[target]])
    sums = np.array([np.sum(v, axis=0) for v in blocks.values()])
    sizes = np.array([len(x) for x in blocks.values()])
    effective = len(sizes)
    score = np.sqrt(sums.sum(axis=0) / sizes.sum())
    result = {"method_rmse": float(score[0]), "reference_rmse": float(score[1]),
              "diff_rmse": float(score[0] - score[1]), "paired_windows": int(sizes.sum()),
              "time_blocks": effective, "block_seconds": seconds}
    if effective >= 4:
        rng = np.random.default_rng(20261123)
        sample = rng.integers(effective, size=(5000, effective))
        sampled = np.sqrt(sums[sample].sum(axis=1) / sizes[sample].sum(axis=1, keepdims=True))
        result["interval_95_diff_rmse"] = np.quantile(sampled[:, 0] - sampled[:, 1], [.025, .975]).tolist()
    return result


def decode_dct_reference(packet, shape, roi, strength):
    """Numerically independent inverse transform for selected packet audits."""
    body=np.frombuffer(packet[32:],dtype=np.dtype([("ix","<u2"),("coef","<f2")]))
    field=np.zeros(math.prod(shape),dtype=np.float64)
    field[body["ix"]]=body["coef"]
    field=field.reshape(shape)
    for axis in (0,*range(2,len(shape))):
        n=shape[axis]
        transform=np.cos(np.pi/n*np.arange(n)[:,None]*(np.arange(n)[None,:]+.5))*np.sqrt(2/n)
        transform[0] /= np.sqrt(2)
        field=np.moveaxis(np.moveaxis(field,axis,-1) @ transform,-1,axis)
    positive=np.where(roi)
    coordinates=np.meshgrid(*[np.arange(n) for n in roi.shape],indexing="ij")
    distance=sum(((g-(x.min()+x.max())/2)/((x.max()-x.min()+1)/2))**2
                 for x,g in zip(positive,coordinates))
    return field / np.sqrt(1+strength*np.exp(-.75*distance))


def verify_decoding(path,payload,groups,forecasts):
    package=runtime.ROOT/payload["model_package"]
    config=runtime.read_json(package/"config.json")
    norm=payload["normalization"]
    roi=np.load(package/"roi.npy",allow_pickle=False).astype(bool)
    tests={}
    for item in payload["source_inputs"]:
        key=Path(item["forecast_path"]).stem.removesuffix("_forecast")
        data=WindData(item["source_manifest"])
        tests[key]=_window_sets(data,config,norm,test=True)
    count=0
    for item in payload["packet_files"]:
        if item["codec"]!="joint_roi_dct":
            continue
        records=groups[item["group"],item["budget"],item["codec"]]
        packets=np.load(path/item["file"],mmap_mode="r",allow_pickle=False)
        for i in sorted({0,len(records)//2,len(records)-1}):
            row=records[i]
            tag,index=row["test_manifest"],row["test_index"]
            dense=forecasts[tag][index].astype(np.float64)
            decoded=decode_dct_reference(packets[i].tobytes(),dense.shape,roi,config["roi_strength"])
            _,truth=tests[tag].raw(index)
            mean=np.asarray(norm["mean"]).reshape(-1,*([1]*roi.ndim))
            reconstructed=decoded*norm["scale"]+mean
            coding=((decoded-dense)*norm["scale"])**2
            totals=(reconstructed-truth)**2
            reference={"coding_global_mse":coding.mean(),"coding_roi_mse":coding[...,roi].mean(),
                       "total_global_mse":totals.mean(),"total_roi_mse":totals[...,roi].mean()}
            for metric,value in reference.items():
                if not math.isclose(value,row[metric],rel_tol=6e-5,abs_tol=5e-12):
                    raise ValueError(f"Independent reference decoder disagrees at {item['file']}/{i}/{metric}.")
            count+=1
    return count


def verify_case(path):
    payload = runtime.read_json(path / "codec_results.json")
    rows = runtime.read_json(path / "window_metrics.json")
    if not payload["verified"] or len(rows) != payload["metric_records"]:
        raise ValueError(f"{path.name} lacks a completed metrics matrix.")
    forecasts = {}
    if runtime.sha256(path/"training_forecast.npy") != payload["training_forecast_sha256"]:
        raise ValueError(f"{path.name} training forecast cache differs from the fitted projection input.")
    for name in payload["source_inputs"]:
        cache = path/name["forecast_path"]
        if runtime.sha256(cache) != name["forecast_sha256"]:
            raise ValueError(f"{path.name} forecast array changed after evaluation.")
        forecasts[cache.stem.removesuffix("_forecast")] = np.load(cache,mmap_mode="r",allow_pickle=False)
    by_window = defaultdict(list)
    groups = defaultdict(list)
    for r in rows:
        by_window[(r["group_id"], r["case_id"], r["start_index"])].append(r)
        groups[(r["group_id"], r["wire_bytes"], r["codec"])].append(r)
    combination_count = len(BUDGETS) * payload["method_count"]
    for key, samples in by_window.items():
        if len({row["forecast_sha256"] for row in samples}) != 1:
            raise AssertionError(f"Not all codecs shared a forecast at {key}.")
        if len({(row["codec"], row["wire_bytes"]) for row in samples}) != combination_count:
            raise AssertionError(f"Incomplete condition crossing at {key}.")
        if len({row["forecast_global_mse"] for row in samples}) != 1:
            raise AssertionError(f"Forecast error should be identical at {key}.")
        first=samples[0]
        cache_index={(r["test_manifest"],r["test_index"]) for r in samples}
        crop=forecasts[first["test_manifest"]][first["test_index"]]
        if len(cache_index)!=1 or sha256(np.ascontiguousarray(crop).tobytes()).hexdigest()!=first["forecast_sha256"]:
            raise AssertionError(f"Recorded forecast is not the persisted fixed field at {key}.")
    for packed in payload["packet_files"]:
        packet = path / packed["file"]
        matrix = np.load(packet, mmap_mode="r", allow_pickle=False)
        if (runtime.sha256(packet) != packed["sha256"] or matrix.dtype != "uint8"
                or matrix.shape != (packed["windows"], packed["budget"])):
            raise AssertionError(f"Wire evidence mismatch at {packet.name}.")
        # Header payload byte count is little endian uint32 at byte offset 12.
        for header in matrix[:, :32]:
            if int.from_bytes(header[12:16].tobytes(), "little") != packed["budget"] - 32:
                raise AssertionError(f"Invalid payload count in {packet.name}.")
        body=np.ascontiguousarray(matrix[:,32:])
        if matrix[0,:4].tobytes()==b"WCC1":
            sparse=body.view(SPARSE_ENTRY)
            ids=sparse["index"].astype(np.int64)
            coeff_total=math.prod(next(iter(forecasts.values())).shape[1:])
            if np.any(ids>=coeff_total) or (np.diff(ids,axis=1)<=0).any() or not np.isfinite(sparse["value"]).all():
                raise ValueError(f"Invalid sparse coefficients in {packet.name}.")
        elif matrix[0,:4].tobytes()!=b"WCP1" or not np.isfinite(body.view("<f4")).all():
            raise ValueError(f"Invalid projection coefficients in {packet.name}.")
    comparisons = []
    seconds = 5.0 if path.name == "piv" else max(30., 20. * payload["future_dt_seconds"])
    for summary in payload["metrics"]:
        key = (summary["group"], summary["wire_bytes"], summary["codec"])
        items = groups[key]
        if len(items) != summary["windows"]:
            raise ValueError(f"Missing window metrics at {key}")
        for endpoint in ("coding_global_mse", "coding_roi_mse", "total_global_mse", "total_roi_mse"):
            value = math.sqrt(math.fsum(r[endpoint] for r in items) / len(items))
            if not math.isclose(value, summary[endpoint.replace("_mse", "_rmse")], rel_tol=1e-10):
                raise ValueError(f"RMSE did not reconcile for {key} {endpoint}.")
        if key[2] != "joint_roi_dct":
            continue
        for ref in ("frame_roi_dct", "joint_roi_haar", "frame_roi_pod", "joint_roi_pod"):
            paired = {key[2]: items, ref: groups[(key[0], key[1], ref)]}
            for target in ("coding_global_mse", "coding_roi_mse", "total_global_mse", "total_roi_mse"):
                comparisons.append({"group": key[0], "wire_bytes": key[1], "reference": ref, "metric": target,
                                    **bootstrap(paired, key[2], ref, target, seconds)})
    return payload, comparisons, verify_decoding(path,payload,groups,forecasts)


def average_seeds(paths):
    indexed = defaultdict(list)
    for path in paths:
        for r in runtime.read_json(path):
            indexed[(r["case_id"], r["start_index"])].append(r)
    summary = []
    for entries in indexed.values():
        if len(entries) != len(paths):
            raise ValueError("Main study seed windows fail to align.")
        out = {key: entries[0][key] for key in ("case_id", "start_index", "forecast_time", "group_id")}
        for region in ("global", "roi"):
            out[f"{region}_mse"] = float(np.mean([r[f"{region}_mse"] for r in entries]))
            for lead in range(4):
                out[f"{region}_mse_lead{lead+1}"] = float(np.mean(
                    [r[f"{region}_mse_per_lead"][lead] for r in entries]
                ))
        summary.append(out)
    return summary


def predictor_intervals():
    old = runtime.read_json(STUDY / "study_summary.json")["chosen_on_validation"]
    comparisons = []
    for key, folder in (("awesco_primary", "awesco_primary_20261123"), ("piv_primary", "piv_primary_20261123")):
        selected = old[key]["method"]
        results = {}
        for method in (selected, "sparse_advection"):
            results[method] = average_seeds([
                runtime.ROOT / "runs" / folder / f"{method}_r16_s{seed}" / "test_records.json"
                for seed in (11, 29, 47)
            ])
        for seconds in ((15., 30., 60.) if key.startswith("awesco") else (2.5, 5., 10.)):
            for target in ("global_mse", "roi_mse", "global_mse_lead4", "roi_mse_lead4"):
                comparisons.append({"study": key, "metric": target,
                                    **bootstrap(results, selected, "sparse_advection", target, seconds)})
    return comparisons


def main():
    payloads, pairs = [], []
    reference_decodes=0
    for results in sorted(OUT.glob("*/codec_results.json")):
        payload, comparisons, checked = verify_case(results.parent)
        payloads.append(payload)
        pairs.extend(comparisons)
        reference_decodes+=checked
    if not {"awesco", "piv"}.issubset({p["case"] for p in payloads}):
        raise ValueError("Both original corpora are required for the supplement.")
    audit = {
        "status": "verified",
        "message_count": sum(p["metric_records"] for p in payloads),
        "independently_decoded_packet_samples":reference_decodes,
        "shared_input_window_count": sum(
            p["metric_records"] // (len(BUDGETS) * p["method_count"]) for p in payloads
        ),
        "metrics": [r for p in payloads for r in p["metrics"]],
        "cases": [{
            "case": p["case"], "training_windows": p["training_windows"],
            "dt_seconds": p["future_dt_seconds"], "model_sha256": p["model_sha256"],
            "native_roundtrip_maxdiff_at_288": p["max_original_codec_roundtrip_diff_normalized_at_288"],
            "metric_records": p["metric_records"], "test_sources": p["source_inputs"],
        } for p in payloads],
        "codec_block_intervals": pairs,
        "predictor_block_intervals": predictor_intervals(),
        "uncertainty_scope": (
            "Descriptive conditional paired block bootstrap. Windows within contiguous time blocks "
            "and repeated seeds are not independent. No inference across weather events."
        ),
    }
    runtime.write_json(OUT / "summary.json", audit)
    print(f"{audit['message_count']} actual packets checked over {audit['shared_input_window_count']} unique forecasts.")


if __name__ == "__main__":
    main()
