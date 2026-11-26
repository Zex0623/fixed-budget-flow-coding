#!/usr/bin/env python3
"""Compare temporal bases and lead-wise forecast calibration at fixed packet sizes."""

from collections import defaultdict
from hashlib import sha256
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from windlab import runtime

runtime.configure()

import numpy as np
import torch

from run_codec_control import OUT, STUDY, PhysicalMetrics, read_frozen, safe_path
from summarize_codec_control import bootstrap
from windlab.codec_control import BUDGETS, SPARSE_ENTRY, ForecastPacket, TransformCodec
from windlab.data import WindData
from windlab.engine import _window_sets, seed_everything


DESTINATION = STUDY / "temporal_controls"
INPUT_CASES = ("awesco", "piv", "external_les")
BASIS_CONTROLS = ("temporal_pod", "temporal_mean")
PREDICTOR_CONTROLS = ("leadwise_ridge", "frozen_advection")
RECORD_KEYS = ("group_id", "case_id", "start_index", "forecast_time")
PROTOCOL = {
    "budgets": list(BUDGETS),
    "sources": list(INPUT_CASES),
    "controls": {
        "temporal_pod": (
            "The rows of the orthogonal time basis are eigenvectors of the uncentered "
            "ROI-weighted second-moment matrix of training-window forecasts. The spatial DCT, "
            "packet header, support budget, binary16 rounding and input forecasts match joint DCT."
        ),
        "temporal_mean": (
            "Retain the constant temporal mode only and spend the full shared support budget "
            "in its spatial DCT. Multiply the time mean by sqrt(H) before encoding and "
            "scale by its inverse on output. Reconstruct all H time levels."
        ),
        "leadwise_ridge": (
            "Use the same four physical candidates and frozen-advection anchor. Fit one ridge "
            "coefficient vector per lead and component in the weighted physical grid, on training "
            "windows only. Use the same penalty and coefficient bounds as spectral calibration. "
            "Evaluate all predictors through the same joint DCT codec."
        ),
        "frozen_advection": "Use the uncalibrated frozen-advection anchor and the same joint DCT.",
    },
    "comparison": (
        "Compare the new encoding methods on the same stored predictions. Compare the new "
        "predictors with the archived fixed spectral predictor under the same codec and per source, "
        "budget and window. Retain every test window."
    ),
    "sampling": (
        "Reuse the previously fixed splits, normalization and representative models. The AWESCO c0 "
        "fit is reused on c1 and c2. The illustrative cut uses the middle AWESCO c0 test window, "
        "upper middle height, fourth lead and first velocity component."
    ),
    "statistics": (
        "Pooled MSE over held-out windows, with pooled RMSE after taking the square root. "
        "Sensitivity intervals at 288 bytes use paired resampling with group-specific block "
        "lengths declared in the script."
    ),
}


class LearnedTimeDct(TransformCodec):
    def __init__(self, shape, sqrt_weight, time_basis):
        spatial = TransformCodec("spatial", shape, sqrt_weight, "dct", False)
        self.sqrt_weight = spatial.sqrt_weight
        self.transforms = [(0, time_basis), *spatial.transforms]
        arrays = [self.sqrt_weight, *(matrix for _, matrix in self.transforms)]
        ForecastPacket.__init__(self, "temporal_pod", shape, arrays, sparse=True)


class MeanDct(TransformCodec):
    def __init__(self, shape, sqrt_weight):
        super().__init__("temporal_mean", (1, *shape[1:]), sqrt_weight, "dct", False)
        self.horizon = shape[0]
        self.factor = np.float32(math.sqrt(self.horizon))
        arrays = [self.sqrt_weight, *(matrix for _, matrix in self.transforms), self.factor]
        ForecastPacket.__init__(self, self.name, shape, arrays, sparse=True)
        self.shape = (1, *shape[1:])

    def encode(self, forecast, budget):
        coefficient = forecast.mean(axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
        return super().encode(coefficient * self.factor, budget)

    def decode(self, packet):
        repeated = super().decode(packet) / self.factor
        return np.broadcast_to(repeated, (self.horizon, *self.shape[1:]))


def fit_time_basis(train_forecast, sqrt_weight):
    leads = train_forecast.shape[1]
    second_moment = np.zeros((leads, leads), dtype=np.float64)
    for start in range(0, len(train_forecast), 8):
        block = np.asarray(train_forecast[start:start + 8], dtype=np.float64) * sqrt_weight
        matrix = np.moveaxis(block, 1, 0).reshape(leads, -1)
        second_moment += matrix @ matrix.T
    eigenvalues, eigenvectors = np.linalg.eigh(second_moment)
    basis = eigenvectors[:, ::-1].T.copy()
    pivot = basis[np.arange(leads), np.abs(basis).argmax(axis=1)]
    basis *= np.sign(pivot)[:, None]
    assert np.allclose(basis @ basis.T, np.eye(leads), atol=1e-12)
    return np.ascontiguousarray(basis.astype(np.float32)), eigenvalues[::-1]


@torch.inference_mode()
def physical_lead_candidates(model, histories):
    temporal = model.candidates(histories)
    leads = torch.einsum("kh,bpkd->bphd", model.cosines, temporal)
    return leads.reshape(len(histories), 4, model.horizon, model.channels, -1).numpy()


def blend_features(candidates):
    anchor = candidates[:, 2]
    deltas = np.stack(
        (candidates[:, 0] - anchor, candidates[:, 1] - anchor, candidates[:, 3] - anchor, anchor),
        axis=-1,
    )
    return anchor, deltas


def fit_blend(model, train, sqrt_weight):
    weights = sqrt_weight.astype(np.float64).ravel() ** 2
    gram = np.zeros((model.horizon, model.channels, 4, 4), dtype=np.float64)
    right = np.zeros(gram.shape[:-1], dtype=np.float64)
    for start in range(0, len(train), 8):
        batch = [train[i] for i in range(start, min(start + 8, len(train)))]
        histories = torch.stack([x for x, _ in batch])
        future = torch.stack([y for _, y in batch]).reshape(
            len(batch), model.horizon, model.channels, -1
        ).numpy()
        anchor, deltas = blend_features(physical_lead_candidates(model, histories))
        deltas = deltas.astype(np.float64)
        gram += np.einsum("bhcnp,bhcnq,n->hcpq", deltas, deltas, weights, optimize=True)
        right += np.einsum("bhcnp,bhcn,n->hcp", deltas, future - anchor, weights, optimize=True)
    trace = np.trace(gram, axis1=-2, axis2=-1)
    penalty = np.maximum(0.03 * trace + 0.00005 * trace.max(), 1e-8)
    fitted = np.linalg.solve(gram + penalty[..., None, None] * np.eye(4), right[..., None])[..., 0]
    return np.asarray(np.clip(fitted, -1., 1.5), dtype=np.float32)


def temporal_energy(field, sqrt_weight):
    weighted = np.asarray(field, dtype=np.float64) * sqrt_weight
    constant = len(weighted) * np.square(weighted.mean(axis=0)).sum()
    return float(constant), float(np.square(weighted).sum())


def packet_array(original, directory, group, codec, budget):
    reference, = (
        row for row in original["packet_files"]
        if (row["group"], row["codec"], row["budget"]) == (group, codec, budget)
    )
    file = directory / reference["file"]
    assert runtime.sha256(file) == reference["sha256"]
    data = np.load(file, allow_pickle=False)
    assert data.dtype == np.uint8 and data.shape == (reference["windows"], budget)
    return data


def evaluate_group(case_dir, protocol, weight, roi, norm, model, test, input_field, entries, saved, blend):
    group = entries[0]["group_id"]
    group_dir = DESTINATION / group
    group_dir.mkdir(exist_ok=True)
    shape = input_field.shape[1:]
    joint = TransformCodec("joint_roi_dct", shape, weight, "dct", True)
    codec_methods = (LearnedTimeDct(shape, weight, blend["basis"]), MeanDct(shape, weight))
    features = math.prod(shape[1:])
    result = defaultdict(list)
    energy = []
    packet_counts = defaultdict(list)
    original_packets = {rate: packet_array(protocol, case_dir, group, "joint_roi_dct", rate) for rate in BUDGETS}
    packets = {
        (method, rate): np.empty((len(entries), rate), dtype=np.uint8)
        for method in (*BASIS_CONTROLS, *PREDICTOR_CONTROLS) for rate in BUDGETS
    }
    metrics = PhysicalMetrics(test.data, norm, roi, weight)
    for local, row in enumerate(entries):
        index = row["test_index"]
        field = input_field[index]
        digest = sha256(np.ascontiguousarray(field).tobytes()).hexdigest()
        assert digest == row["forecast_sha256"]
        metadata = {k: row[k] for k in RECORD_KEYS}
        assert all(metadata[k] == test.info(index)[k] for k in RECORD_KEYS)
        _, truth = test.raw(index)
        context = metrics.for_window(field, truth)
        mean = metrics.mean
        net_truth = (truth - mean) / metrics.scale
        energy.append((*temporal_energy(field, weight), *temporal_energy(net_truth, weight)))
        candidates = physical_lead_candidates(model, test[index][0][None])
        anchor, deltas = blend_features(candidates)
        leadwise = anchor + np.einsum("bhcnp,hcp->bhcn", deltas, blend["weights"], optimize=True)
        predictions = {
            "leadwise_ridge": leadwise.reshape(shape),
            "frozen_advection": anchor.reshape(shape),
        }
        contexts = {name: metrics.for_window(features_, truth) for name, features_ in predictions.items()}
        for rate in BUDGETS:
            decoded_joint = joint.decode(original_packets[rate][local].tobytes())
            underlying = saved[group, "joint_roi_dct", rate][local]
            current_mse = float(np.mean((decoded_joint * metrics.scale + mean - truth) ** 2))
            assert math.isclose(current_mse, underlying["total_global_mse"], abs_tol=1e-10, rel_tol=1e-6)
            idx = np.frombuffer(original_packets[rate][local, 32:], dtype=SPARSE_ENTRY)["index"]
            packet_counts[rate].append(int(np.count_nonzero(idx >= features)))
            for codec in codec_methods:
                encoded = codec.encode(field, rate)
                assert len(encoded) == rate
                packets[codec.name, rate][local] = np.frombuffer(encoded, dtype=np.uint8)
                result[codec.name, rate].append({**metadata, **metrics.row(codec.decode(encoded), context)})
            for method, forecast in predictions.items():
                encoded = joint.encode(forecast, rate)
                assert len(encoded) == rate
                packets[method, rate][local] = np.frombuffer(encoded, dtype=np.uint8)
                result[method, rate].append({**metadata, **metrics.row(joint.decode(encoded), contexts[method])})
            if group == "awesco_c0" and rate == 288 and local == len(entries) // 2:
                z = shape[-3] // 2
                np.savez_compressed(
                    DESTINATION / "awesco_c0_cut.npz",
                    reference=truth[-1, 0, z],
                    prediction=context[0][-1, 0, z],
                    reconstruction=(decoded_joint * metrics.scale + mean)[-1, 0, z],
                    t=row["forecast_time"], lead=test.data.dt * shape[0],
                    z=test.data.spec["coordinate_origin_zyx"][0] + z * test.data.spacing[0],
                    x=np.arange(shape[-1]) * test.data.spacing[-1] + test.data.spec["coordinate_origin_zyx"][-1],
                    y=np.arange(shape[-2]) * test.data.spacing[-2] + test.data.spec["coordinate_origin_zyx"][-2],
                )

    packet_meta = {}
    for (method, rate), array in packets.items():
        path = group_dir / f"{method}_{rate}.npy"
        np.save(path, array, allow_pickle=False)
        disk = np.load(path, allow_pickle=False)
        assert np.array_equal(disk, array)
        packet_meta[path.name] = {"sha256": runtime.sha256(path), "records": len(array), "wire_bytes": rate}
    rows = [
        {**item, "method": method, "wire_bytes": rate}
        for (method, rate), items in result.items() for item in items
    ]
    runtime.write_json(group_dir / "window_metrics.json", rows)
    totals = np.sum(np.asarray(energy), axis=0)
    return result, {
        "group": group,
        "windows": len(entries),
        "forecast_temporal_mean_fraction": float(totals[0] / totals[1]),
        "reference_temporal_mean_fraction": float(totals[2] / totals[3]),
        "mean_nonconstant_slots": {str(rate): float(np.mean(items)) for rate, items in packet_counts.items()},
        "decoder_bytes": {codec.name: codec.decoder_bytes for codec in (*codec_methods, joint)},
        "packet_files": packet_meta,
        "window_metrics_sha256": runtime.sha256(group_dir / "window_metrics.json"),
    }


def summarize(group, method, rate, rows):
    first = rows[0]
    stats = {
        "group": group, "method": method, "wire_bytes": rate, "windows": len(rows)
    }
    for name in ("total", "forecast", "coding"):
        for region in ("global", "roi"):
            key = f"{name}_{region}_mse"
            stats[key.replace("_mse", "_rmse")] = math.sqrt(math.fsum(r[key] for r in rows) / len(rows))
            if f"{key}_by_lead" in first:
                stats[key.replace("_mse", "_rmse") + "_by_lead"] = np.sqrt(
                    np.mean([row[f"{key}_by_lead"] for row in rows], axis=0)
                ).tolist()
    stats["cross_global_mse"] = float(np.mean([r["cross_global_mse"] for r in rows]))
    return stats


def run_case(case):
    directory = OUT / case
    original = runtime.read_json(directory / "codec_results.json")
    model, config, norm, roi, model_hash = read_frozen(safe_path(original["model_package"]))
    train_data = WindData(safe_path(original["predictor_training_manifest"]))
    assert model_hash == original["model_sha256"] and runtime.sha256(train_data.path) == norm["manifest_sha256"]
    train, _ = _window_sets(train_data, config, norm)
    sqrt_weight = model.spatial_weight.numpy()
    train_path = directory / "training_forecast.npy"
    assert runtime.sha256(train_path) == original["training_forecast_sha256"]
    training = np.load(train_path, mmap_mode="r", allow_pickle=False)
    assert len(training) == len(train) == original["training_windows"]
    basis, eigenvalues = fit_time_basis(training, sqrt_weight)
    weights = fit_blend(model, train, sqrt_weight)
    blend = {"basis": basis, "weights": weights}
    base = defaultdict(list)
    for row in runtime.read_json(directory / "window_metrics.json"):
        base[row["group_id"], row["codec"], row["wire_bytes"]].append(row)
    all_metrics, all_intervals, groups = [], [], []
    for item in original["source_inputs"]:
        test_data = WindData(safe_path(item["source_manifest"]))
        assert runtime.sha256(test_data.path) == item["source_manifest_sha256"]
        test = _window_sets(test_data, config, norm, test=True)
        path = directory / item["forecast_path"]
        assert len(test) == item["windows"] and runtime.sha256(path) == item["forecast_sha256"]
        input_field = np.load(path, mmap_mode="r", allow_pickle=False)
        split = path.stem.removesuffix("_forecast")
        grouped = defaultdict(list)
        for i in range(len(test)):
            grouped[test.info(i)["group_id"]].append(i)
        for group, indices in grouped.items():
            old_rows = base[group, "joint_roi_dct", 288]
            assert [r["test_index"] for r in old_rows] == indices and all(r["test_manifest"] == split for r in old_rows)
            new, group_summary = evaluate_group(
                directory, original, sqrt_weight, roi, norm, model, test, input_field, old_rows, base, blend
            )
            groups.append(group_summary)
            for rate in BUDGETS:
                for codec in ("joint_roi_dct", "frame_roi_dct", "joint_roi_pod"):
                    all_metrics.append(summarize(group, codec, rate, base[group, codec, rate]))
                for method in (*BASIS_CONTROLS, *PREDICTOR_CONTROLS):
                    all_metrics.append(summarize(group, method, rate, new[method, rate]))
            rate = 288
            default = 5. if case == "piv" else max(30., 20. * test_data.dt)
            for method, target in (
                ("temporal_pod", "coding_global_mse"),
                ("temporal_mean", "coding_global_mse"),
                ("leadwise_ridge", "total_global_mse"),
                ("frozen_advection", "total_global_mse"),
            ):
                rows = {method: new[method, rate], "joint_roi_dct": base[group, "joint_roi_dct", rate]}
                for seconds in (default * 2 / 3, default, default * 1.5):
                    interval = bootstrap(rows, method, "joint_roi_dct", target, seconds)
                    all_intervals.append({"group": group, "method": method, "target": target, **interval})
            print(f"{group}: {len(indices)} windows, {len(indices) * len(BUDGETS) * 4} serialized comparisons.", flush=True)
    return all_metrics, all_intervals, groups, {
        "case": case,
        "training_windows": len(train),
        "training_forecast_sha256": original["training_forecast_sha256"],
        "predictor_sha256": model_hash,
        "uncentered_temporal_basis": basis.tolist(),
        "training_temporal_eigenvalues": eigenvalues.tolist(),
        "leadwise_weights": weights.tolist(),
    }


def main():
    seed_everything(11, threads=2)
    DESTINATION.mkdir(exist_ok=True)
    plan = DESTINATION / "protocol.json"
    if plan.exists():
        assert runtime.read_json(plan) == PROTOCOL
    else:
        runtime.write_json(plan, PROTOCOL)
    metrics, intervals, groups, training = [], [], [], []
    for case in INPUT_CASES:
        entries, pairs, diagnostics, fit = run_case(case)
        metrics.extend(entries)
        intervals.extend(pairs)
        groups.extend(diagnostics)
        training.append(fit)
    packets = sum(item["records"] for group in groups for item in group["packet_files"].values())
    assert len(metrics) == 105 and len(groups) == 5 and packets == 5616
    assert len(intervals) == 60 and sum(g["windows"] for g in groups) == 468
    runtime.write_json(DESTINATION / "summary.json", {
        "status": "verified",
        "new_actual_packets": packets,
        "window_count": 468,
        "protocol_sha256": runtime.sha256(plan),
        "original_fixed_forecast_summary_sha256": runtime.sha256(OUT / "summary.json"),
        "coding_and_forecast_metrics": metrics,
        "conditioned_block_intervals": intervals,
        "groups": groups,
        "training": training,
        "cut_sha256": runtime.sha256(DESTINATION / "awesco_c0_cut.npz"),
    })
    print(f"Verified {packets} added packets on 468 held-out windows.", flush=True)


if __name__ == "__main__":
    main()
