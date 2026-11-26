"""Replay the published forecasts and packets for physical and overhead controls."""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import math
from types import SimpleNamespace

from run_codec_statistics import (
    CASES, GROUPS, JOINT, RATES, RESULTS, STUDY, WINDOW_FIELDS,
    paired, pooled_rmse, write_csv,
)
from run_codec_control import OUT, PhysicalMetrics, read_frozen, safe_path
from run_temporal_controls import MeanDct, packet_array
from run_scientific_codecs import ZFP_MIN_BLOCK_BITS, serialized_zfp_bytes, zfpy, zfp_payload
from run_wider_crop import BUDGET, ENTRY32, GlobalDCT32, weight_and_roi
from windlab import runtime
from windlab.codec_control import SPARSE_ENTRY, TransformCodec, transform_axis
from windlab.data import WindData
from windlab.engine import _window_sets, seed_everything
from windlab.model import _HEADER
from windlab.predictive_codec import time_cosines

import numpy as np


def coefficients(field, codec):
    result = field * codec.sqrt_weight
    for axis, matrix in codec.transforms:
        result = transform_axis(result, axis, matrix.T)
    return result


def kinematics(field, spacing):
    dy, dx = spacing[-2:]
    dvdx = (field[:, 1, ..., 1:-1, 2:] - field[:, 1, ..., 1:-1, :-2]) / (2 * dx)
    dudy = (field[:, 0, ..., 2:, 1:-1] - field[:, 0, ..., :-2, 1:-1]) / (2 * dy)
    return dvdx - dudy


def centroid(vorticity, roi, spacing):
    strength = vorticity[:, roi] ** 2
    dy, dx = spacing[-2:]
    y, x = np.nonzero(roi)
    coordinates = np.column_stack(((x + 1) * dx, (y + 1) * dy))
    assert np.all(strength.sum(axis=1) > 0)
    return (strength @ coordinates) / strength.sum(axis=1, keepdims=True)


def physical_row(decoded, metrics, context, truth_curl, metadata, codec):
    result = metrics.row(decoded, context)
    physical = decoded.astype(np.float64) * metrics.scale + metrics.mean
    curl = kinematics(physical, metrics.spacing)
    inner_roi = metrics.roi[..., 1:-1, 1:-1]
    result["vorticity_global_mse"] = float(np.mean((curl - truth_curl) ** 2))
    result["vorticity_roi_mse"] = float(np.mean((curl - truth_curl)[:, inner_roi] ** 2))
    if curl.ndim == 3:
        a, b = (centroid(sample, inner_roi, metrics.spacing) for sample in (curl, truth_curl))
        residual = (a[-1] - a[0]) - (b[-1] - b[0])
        result["enstrophy_centroid_motion_mse"] = float(residual @ residual)
    return {**metadata, "codec": codec, "wire_bytes": 288, **result}, curl


def headerless_rows(forecast, weight, metrics, context, meta):
    field = np.ascontiguousarray((forecast * weight).swapaxes(0, 1)).reshape(-1, *forecast.shape[2:])
    blocks = math.prod((n + 3) // 4 for n in field.shape)
    for budget in RATES:
        block_bits = ((budget // 8) * 64) // blocks
        details = {**meta, "codec": "zfp_headerless_weighted", "wire_bytes": budget,
                   "fits": block_bits >= ZFP_MIN_BLOCK_BITS, "blocks_per_field": blocks}
        if not details["fits"]:
            yield {**details, "minimum_zfp_wire_bytes": serialized_zfp_bytes(field.shape, ZFP_MIN_BLOCK_BITS)}, None
            continue
        payload = zfp_payload(field, block_bits)
        packet = payload.ljust(budget, b"\0")
        assert len(packet) == budget and not any(packet[len(payload):])
        restored = zfpy._decompress(packet[:len(payload)], zfpy.type_float, field.shape,
                                    rate=block_bits / 4**field.ndim)
        assert restored.shape == field.shape and np.isfinite(restored).all()
        decoded = restored.reshape(forecast.swapaxes(0, 1).shape).swapaxes(0, 1) / weight
        yield {**details, "bits_per_block": block_bits, "payload_bytes": len(payload),
               "padding_bytes": budget - len(payload), **metrics.row(decoded, context)}, packet


def collect_diagnostics(extension):
    physical, modes, full_zfp, uniform_rows = [], [], [], []
    palm_bitwise_matches = 0
    full_packets = defaultdict(list)
    maxima = defaultdict(float)
    for case in CASES:
        case_dir = OUT / case
        contract = runtime.read_json(case_dir / "codec_results.json")
        model, cfg, norm, roi, proof = read_frozen(safe_path(contract["model_package"]))
        assert proof == contract["model_sha256"] and norm == contract["normalization"]
        weight = model.spatial_weight.numpy()
        original = runtime.read_json(case_dir / "window_metrics.json")
        main = defaultdict(list)
        for row in original:
            main[row["group_id"], row["codec"], row["wire_bytes"]].append(row)
        for source in contract["source_inputs"]:
            manifest, array = safe_path(source["source_manifest"]), case_dir / source["forecast_path"]
            assert runtime.sha256(manifest) == source["source_manifest_sha256"]
            assert runtime.sha256(array) == source["forecast_sha256"]
            data = WindData(manifest)
            windows = _window_sets(data, cfg, norm, test=True)
            values = np.load(array, mmap_mode="r", allow_pickle=False)
            assert values.shape[0] == len(windows) == source["windows"]
            shape = values.shape[1:]
            joint = TransformCodec(JOINT, shape, weight, "dct", True)
            frame = TransformCodec("frame_roi_dct", shape, weight, "dct", False)
            mean = MeanDct(shape, weight)
            unit = np.ones_like(weight)
            uniform_joint = TransformCodec("joint_uniform_dct", shape, unit, "dct", True)
            uniform_mean = MeanDct(shape, unit)
            metrics = PhysicalMetrics(data, norm, roi, weight)
            groups = defaultdict(list)
            for i in range(len(windows)):
                groups[windows.info(i)["group_id"]].append(i)
            for group, indices in groups.items():
                expected = GROUPS[group][0]
                assert len(indices) == expected
                packets = {rate: packet_array(contract, case_dir, group, JOINT, rate) for rate in RATES}
                framed = packet_array(contract, case_dir, group, frame.name, 288)
                uniform_packets = packet_array(contract, case_dir, group, uniform_joint.name, 288)
                extra = STUDY / "temporal_controls" / group
                extra_group, = (g for g in extension["groups"] if g["group"] == group)
                mean_path = extra / "temporal_mean_288.npy"
                assert runtime.sha256(mean_path) == extra_group["packet_files"][mean_path.name]["sha256"]
                means = np.load(mean_path, allow_pickle=False)
                archived_zfp = np.load(STUDY.parent / "20261125/zfp_reference" /
                                       f"{group}_zfp_full_budget_weighted_288_packets.npy",
                                       allow_pickle=False)
                for local, index in enumerate(indices):
                    info = windows.info(index)
                    meta = {key: info[key] for key in WINDOW_FIELDS}
                    field = values[index]
                    reference = main[group, JOINT, 288][local]
                    assert all(reference[k] == v for k, v in meta.items())
                    assert reference["forecast_sha256"] == sha256(field.tobytes()).hexdigest()
                    _, truth = windows.raw(index)
                    context = metrics.for_window(field, truth)
                    truth_curl = kinematics(context[1], data.spacing)
                    decoded = {
                        JOINT: joint.decode(packets[288][local].tobytes()),
                        frame.name: frame.decode(framed[local].tobytes()),
                        mean.name: mean.decode(means[local].tobytes()),
                    }
                    if group == "palm_1d_lsm":
                        palm_bitwise_matches += int(np.array_equal(decoded[JOINT], decoded[mean.name]))
                    uniform_out = {"joint_uniform_dct": uniform_joint.decode(uniform_packets[local].tobytes()),
                                   "mean_uniform_dct": uniform_mean.decode(uniform_mean.encode(field, 288))}
                    for name, reconstruction in uniform_out.items():
                        uniform_rows.append({**meta, "codec": name, **metrics.row(reconstruction, context)})
                    curls = {}
                    for name, reconstruction in decoded.items():
                        item, curls[name] = physical_row(reconstruction, metrics, context, truth_curl, meta, name)
                        physical.append(item)
                    if case == "piv" and local == len(indices) // 2:
                        load = {name: c[[0, -1]] for name, c in curls.items()}
                        np.savez_compressed(RESULTS / "wake_vorticity_example.npz", truth=truth_curl[[0, -1]],
                                            forecast_time=info["forecast_time"], spacing=data.spacing, **load)

                    joint_field = coefficients(field, joint)
                    unweighted = transform_axis(field, 0, joint.transforms[0][1].T)
                    truth_normalized = (context[1] - metrics.mean) / metrics.scale
                    truth_time = transform_axis(truth_normalized * weight, 0, joint.transforms[0][1].T)
                    energies = {}
                    for name, arr in (("weighted", joint_field), ("uniform", unweighted), ("truth_weighted", truth_time)):
                        energies[name] = np.square(arr.reshape(4, -1), dtype=np.float64).sum(axis=1).tolist()
                    flat = joint_field.ravel()
                    for name, arr in ((JOINT, flat), (frame.name, coefficients(field, frame)),
                                      (mean.name, coefficients(field.mean(axis=0, keepdims=True, dtype=np.float64).astype(np.float32) * mean.factor, mean))):
                        peak = float(np.abs(arr).max())
                        assert math.isfinite(peak) and peak <= np.finfo(np.float16).max
                        maxima[name] = max(maxima[name], peak)
                    for rate, arr in packets.items():
                        entries = np.frombuffer(arr[local, _HEADER.size :], dtype=SPARSE_ENTRY)
                        idx = entries["index"].astype(np.int64)
                        bins = idx // math.prod(shape[1:])
                        q = entries["value"].astype(np.float64)
                        assert np.array_equal(flat[idx].astype("<f2"), entries["value"])
                        gain = 2 * flat[idx] * q - q * q
                        modes.append({**meta, "wire_bytes": rate, **energies,
                                      "selected_by_mode": np.bincount(bins, minlength=4).tolist(),
                                      "gain_by_mode": np.bincount(bins, weights=gain, minlength=4).tolist()})
                    for row, packet in headerless_rows(field, weight, metrics, context, meta):
                        full_zfp.append(row)
                        if row["wire_bytes"] == 288:
                            assert packet == archived_zfp[local].tobytes()
                        if packet is not None:
                            full_packets[group, row["wire_bytes"]].append(packet)
                print(f"{group}: replayed {len(indices)} fixed forecasts", flush=True)
    assert len(physical) == len(modes) == len(full_zfp) == 468 * 3
    for (group, rate), items in full_packets.items():
        array = np.frombuffer(b"".join(items), dtype=np.uint8).reshape(-1, rate)
        assert len(items) == GROUPS[group][0]
        path = RESULTS / f"{group}_headerless_zfp_{rate}.npy"
        np.save(path, array, allow_pickle=False)
        assert np.array_equal(np.load(path, allow_pickle=False), array)
    return physical, modes, full_zfp, maxima, uniform_rows, palm_bitwise_matches


def wider_control():
    source = STUDY.parent / "20261125/wider_crop"
    summary = runtime.read_json(source / "summary.json")
    path = source / "frozen_advection.npy"
    assert runtime.sha256(path) == summary["forecast_sha256"]
    records = runtime.read_json(source / "window_metrics.json")
    reference = records["whole_joint32"]
    forecasts = np.load(path, mmap_mode="r", allow_pickle=False)
    _, _, norm, _, _ = read_frozen(STUDY / "model_awesco")
    receipt = summary["source_receipt"]
    data_path = runtime.ROOT / "data/awesco_wide/awesco_c0_wide_test.npy"
    assert runtime.sha256(data_path) == receipt["sha256"]
    data = np.load(data_path, mmap_mode="r", allow_pickle=False)
    weight, roi = weight_and_roi()
    metrics = PhysicalMetrics(SimpleNamespace(mask=np.ones_like(roi), shape=roi.shape, spacing=(10., 10., 10.),
                                               geometry="volume"), norm, roi, weight)
    shape = forecasts.shape[1:]
    tile = GlobalDCT32(shape, weight)
    # A block diagonal spanwise transform tiles the field while retaining one global support pool.
    basis = np.zeros((32, 32), dtype=np.float32)
    basis[:16, :16] = basis[16:, 16:] = time_cosines(16).numpy()
    tile.transforms = [(axis, basis if axis == 3 else matrix) for axis, matrix in tile.transforms]
    header = list(_HEADER.unpack(tile.header))
    header[-1] = int.from_bytes(sha256(tile.header + basis.tobytes()).digest()[:4], "little")
    tile.header = _HEADER.pack(*header)
    assert tile.entries == 90 and tile.entries * ENTRY32.itemsize + _HEADER.size + 4 == BUDGET
    rows, packets = [], []
    for field, ref in zip(forecasts, reference, strict=True):
        assert sha256(field.tobytes()).hexdigest() == ref["forecast_sha256"]
        start = ref["start_index"] + 6
        truth = np.array(data[start:start + 4], dtype=np.float64)
        packet = tile.encode(field)
        packets.append(packet)
        assert len(packet) == BUDGET
        decoded = tile.decode(packet)
        terms = metrics.row(decoded, metrics.for_window(field, truth))
        rows.append({**{key: ref[key] for key in WINDOW_FIELDS}, **terms})
    assert len(rows) == summary["windows"] == 43
    packet_file = RESULTS / "wider_tile_global_pool_576.npy"
    np.save(packet_file, np.frombuffer(b"".join(packets), dtype=np.uint8).reshape(-1, 576), allow_pickle=False)
    assert np.array_equal(np.load(packet_file, allow_pickle=False), np.frombuffer(b"".join(packets), dtype=np.uint8).reshape(-1, 576))
    controls = {key: [paired(rows, reference, key, seconds)
                      for seconds in (20., 30., 45.)]
                for key in ("coding_global_mse", "coding_roi_mse", "total_global_mse", "total_roi_mse")}
    return rows, controls


def main():
    seed_everything(11, threads=2)
    RESULTS.mkdir(parents=True, exist_ok=True)
    extension = runtime.read_json(STUDY / "temporal_controls/summary.json")
    physical, modes, zfp, maxima, uniform, palm_matches = collect_diagnostics(extension)
    wide_rows, wide = wider_control()
    for name, rows in (("physical_windows", physical), ("temporal_modes_windows", modes),
                       ("headerless_zfp_windows", zfp), ("wider_equal_slots_windows", wide_rows),
                       ("uniform_temporal_mean_windows", uniform)):
        runtime.write_json(RESULTS / f"{name}.json", rows)

    mode_summary, physical_summary, physical_pairs, uniform_pairs = [], [], [], []
    for group in GROUPS:
        for rate in RATES:
            sample = [r for r in modes if r["group_id"] == group and r["wire_bytes"] == rate]
            row = {"group": group, "wire_bytes": rate, "windows": len(sample)}
            for field in ("weighted", "uniform", "truth_weighted", "gain_by_mode"):
                totals = np.sum([r[field] for r in sample], axis=0)
                row[field + "_fraction"] = (totals / totals.sum()).tolist()
            row["mean_slots"] = np.mean([r["selected_by_mode"] for r in sample], axis=0).tolist()
            mode_summary.append(row)
        _, seconds, scale = GROUPS[group]
        unweighted_by_method = {m: [r for r in uniform if r["group_id"] == group and r["codec"] == m]
                                for m in ("mean_uniform_dct", "joint_uniform_dct")}
        uniform_pairs.append({"group": group, **paired(unweighted_by_method["mean_uniform_dct"],
                              unweighted_by_method["joint_uniform_dct"], "coding_global_mse", seconds)})
        joint_physical = [r for r in physical if r["group_id"] == group and r["codec"] == JOINT]
        for method in (JOINT, "frame_roi_dct", "temporal_mean"):
            window = [r for r in physical if r["group_id"] == group and r["codec"] == method]
            variables = ("vorticity_global_mse", "vorticity_roi_mse", "divergence_error_mse", "enstrophy_centroid_motion_mse")
            if method != JOINT:
                physical_pairs.extend({"group": group, "codec": method, "endpoint": metric,
                                       **paired(window, joint_physical, metric, seconds)}
                                      for metric in variables if metric in window[0])
            physical_summary.append({"group": group, "codec": method, "windows": len(window),
                                     "spectrum_mismatch": math.fsum(r["spectrum_mismatch"] for r in window) / len(window),
                                     **{m.replace("_mse", "_rmse"): pooled_rmse(window, m)
                                        for m in variables if m in window[0]}})
    write_csv(RESULTS / "physical_summary.csv", physical_summary)
    runtime.write_json(RESULTS / "diagnostics_summary.json", {
        "wide_control": {"layout": "32-byte header, 90 global uint32 indices and binary16 values, 4 bytes padding",
                         "matched_blocks": wide},
        "physical_summary": physical_summary, "physical_pairs": physical_pairs, "mode_summary": mode_summary,
        "uniform_temporal_mean_pairs": uniform_pairs, "palm_288_bitwise_equal_reconstructions": palm_matches,
        "max_abs_normalized_transform_coefficient": dict(maxima),
        "float16_max": float(np.finfo(np.float16).max),
        "zfp_packets_produced": sum(row["fits"] for row in zfp),
    })
    print("Physical, modal, headerless ZFP and equal-slot wide-grid controls verified.", flush=True)


if __name__ == "__main__":
    main()

