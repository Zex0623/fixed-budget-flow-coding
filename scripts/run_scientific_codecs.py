"""Compare complete science-codec packets against the archived common forecasts."""

from __future__ import annotations

import csv
from collections import defaultdict
from hashlib import sha256
from importlib.metadata import version
import math

import numpy as np
from pysz import sz, szAlgorithm, szConfig, szErrorBoundMode
import zfpy

from run_codec_control import OUT, PhysicalMetrics, read_frozen, safe_path
from run_temporal_controls import INPUT_CASES, RECORD_KEYS
from summarize_codec_control import bootstrap
from windlab import runtime
from windlab.codec_control import BUDGETS
from windlab.data import WindData
from windlab.engine import _window_sets, seed_everything
from windlab.model import _HEADER


OUTPUT = runtime.ROOT / "study/20261125/scientific_codecs"
ZFP_MIN_BLOCK_BITS = 9
SZ3_BOUNDS = tuple(2.0 ** (j / 4) for j in range(-24, 17))
REFERENCES = ("joint_roi_dct", "frame_roi_dct")
NEW_METHODS = ("zfp_weighted", "sz3_weighted", "zfp_unweighted", "sz3_unweighted")


def decoder_tag(shape, weight):
    return int.from_bytes(sha256(repr(shape).encode() + weight.tobytes()).digest()[:4], "little")


def serialized_zfp_bytes(shape, block_bits):
    blocks = math.prod((n + 3) // 4 for n in shape)
    return ((blocks * block_bits + 63) // 64) * 8


def zfp_rate(shape, budget):
    blocks = math.prod((n + 3) // 4 for n in shape)
    usable_bits = ((budget - _HEADER.size) // 8) * 64
    block_bits = usable_bits // blocks
    return block_bits if block_bits >= ZFP_MIN_BLOCK_BITS else None


def zfp_payload(field, block_bits):
    payload = zfpy.compress_numpy(field, rate=block_bits / (4**field.ndim), write_header=False)
    if len(payload) != serialized_zfp_bytes(field.shape, block_bits):
        raise ValueError("Unexpected size of the word-aligned ZFP stream")
    return payload


def sz3_payloads(field):
    cfg = szConfig(field.shape)
    cfg.cmprAlgo = szAlgorithm.INTERP_LORENZO
    cfg.errorBoundMode = szErrorBoundMode.ABS
    cfg.openmp = False
    remaining = list(BUDGETS)
    fits = {}
    smallest = math.inf
    for bound in SZ3_BOUNDS:
        cfg.absErrorBound = bound
        compressed, _ = sz.compress(field, cfg)
        payload = compressed.tobytes()
        smallest = min(smallest, len(payload) + _HEADER.size)
        for budget in remaining:
            if len(payload) + _HEADER.size <= budget:
                fits[budget] = (payload, bound)
        remaining = [budget for budget in remaining if budget not in fits]
        if not remaining:
            break
    return fits, int(smallest)


def encode_message(magic, horizon, rate, payload, budget, tag):
    header = _HEADER.pack(magic, 1, 32, horizon, rate, 0, len(payload), tag)
    if len(header) + len(payload) > budget:
        raise ValueError("A complete stream exceeds the requested packet length")
    return (header + payload).ljust(budget, b"\0")


def decode_message(packet, shape, tag):
    magic, ver, header_bytes, horizon, block_bits, reserved, length, ident = _HEADER.unpack_from(packet)
    if (ver, header_bytes, horizon, reserved, ident) != (1, _HEADER.size, shape[0], 0, tag):
        raise ValueError("Packet and decoder settings disagree")
    stop = header_bytes + length
    if not header_bytes < stop <= len(packet) or any(packet[stop:]):
        raise ValueError("Invalid scientific-codec payload length or padding")
    axis_shape = (shape[0] * shape[1], *shape[2:])
    payload = packet[header_bytes:stop]
    if magic == b"WZFR":
        if block_bits < ZFP_MIN_BLOCK_BITS or length != serialized_zfp_bytes(axis_shape, block_bits):
            raise ValueError("Invalid ZFP fixed rate or payload length")
        field = zfpy._decompress(payload, zfpy.type_float, axis_shape, rate=block_bits / (4**len(axis_shape)))
        bound = None
    elif magic == b"WSZA" and block_bits == 0:
        field, config = sz.decompress(np.frombuffer(payload, dtype=np.uint8).copy(), np.dtype("float32"), axis_shape)
        bound = config.absErrorBound
    else:
        raise ValueError("Unknown codec header")
    if not np.isfinite(field).all():
        raise FloatingPointError("The decoded scientific field must be finite")
    return field, bound


def trials(forecast, sqrt_weight, horizon):
    for label, weight in (("weighted", sqrt_weight), ("unweighted", np.ones_like(sqrt_weight))):
        tag = decoder_tag(forecast.shape, weight)
        field = np.ascontiguousarray((forecast * weight).swapaxes(0, 1)).reshape(-1, *forecast.shape[2:])
        fits, smallest_fit = sz3_payloads(field)
        for budget in BUDGETS:
            rate = zfp_rate(field.shape, budget)
            if rate is None:
                yield "zfp_" + label, budget, None, None, {
                    "minimum_wire_bytes": _HEADER.size + serialized_zfp_bytes(field.shape, ZFP_MIN_BLOCK_BITS),
                }
            else:
                payload = zfp_payload(field, rate)
                packet = encode_message(b"WZFR", horizon, rate, payload, budget, tag)
                restored, _ = decode_message(packet, forecast.shape, tag)
                decoded = restored.reshape(forecast.swapaxes(0, 1).shape).swapaxes(0, 1) / weight
                yield "zfp_" + label, budget, packet, decoded, {
                    "payload_bytes": len(payload), "bits_per_block": rate,
                }
            if budget not in fits:
                yield "sz3_" + label, budget, None, None, {"smallest_trial_wire_bytes": smallest_fit}
                continue
            payload, tolerance = fits[budget]
            packet = encode_message(b"WSZA", horizon, 0, payload, budget, tag)
            restored, bound = decode_message(packet, forecast.shape, tag)
            max_error = float(np.abs(restored.astype(np.float64) - field).max())
            rounding = 8 * np.finfo(np.float32).eps * float(np.abs(field).max())
            if bound != tolerance or max_error > tolerance + rounding:
                raise ValueError("SZ3 reconstruction violated the reported absolute tolerance")
            decoded = restored.reshape(forecast.swapaxes(0, 1).shape).swapaxes(0, 1) / weight
            yield "sz3_" + label, budget, packet, decoded, {
                "payload_bytes": len(payload), "bound": tolerance, "max_bounded_field_error": max_error,
            }


def case_rows(case):
    directory = OUT / case
    contract = runtime.read_json(directory / "codec_results.json")
    model, config, norm, roi, model_sha = read_frozen(safe_path(contract["model_package"]))
    assert model_sha == contract["model_sha256"] and norm == contract["normalization"]
    weight = model.spatial_weight.numpy()
    old_rows = {
        (r["test_manifest"], r["test_index"], r["codec"], r["wire_bytes"]): r
        for r in runtime.read_json(directory / "window_metrics.json") if r["codec"] in REFERENCES
    }
    rows, packets = [], defaultdict(list)
    for record in contract["source_inputs"]:
        manifest = safe_path(record["source_manifest"])
        path = directory / record["forecast_path"]
        assert runtime.sha256(manifest) == record["source_manifest_sha256"]
        assert runtime.sha256(path) == record["forecast_sha256"]
        data = WindData(manifest)
        windows = _window_sets(data, config, norm, test=True)
        values = np.load(path, mmap_mode="r", allow_pickle=False)
        assert len(windows) == len(values) == record["windows"]
        counter = PhysicalMetrics(data, norm, roi, weight)
        tag = path.stem.removesuffix("_forecast")
        for i, forecast in enumerate(values):
            info = windows.info(i)
            metadata = {key: info[key] for key in RECORD_KEYS}
            proof = sha256(np.ascontiguousarray(forecast).tobytes()).hexdigest()
            _, truth = windows.raw(i)
            context = counter.for_window(forecast, truth)
            group = metadata["group_id"]
            for codec in REFERENCES:
                for budget in BUDGETS:
                    recorded = old_rows[(tag, i, codec, budget)]
                    assert recorded["forecast_sha256"] == proof and all(recorded[k] == v for k, v in metadata.items())
                    rows.append({**recorded, "fits": True})
            dense_mse = old_rows[(tag, i, REFERENCES[0], 288)]["forecast_global_mse"]
            for codec, budget, packet, decoded, fields in trials(forecast, weight, model.horizon):
                row = {**metadata, "forecast_sha256": proof, "test_manifest": tag, "test_index": i,
                       "codec": codec, "wire_bytes": budget, "fits": packet is not None, **fields}
                if packet is not None:
                    assert len(packet) == budget
                    row.update(counter.row(decoded, context))
                    assert math.isclose(row["forecast_global_mse"], dense_mse, rel_tol=1e-10)
                    packets[group, codec, budget].append((i, packet))
                rows.append(row)
        print(f"{case}/{tag}: {len(windows)} forecasts verified and compared", flush=True)
    written = []
    for (group, codec, budget), items in sorted(packets.items()):
        indices, byte_strings = zip(*items, strict=True)
        array = np.frombuffer(b"".join(byte_strings), dtype=np.uint8).reshape(-1, budget)
        path = OUTPUT / f"{group}_{codec}_{budget}_packets.npy"
        np.save(path, array, allow_pickle=False)
        np.testing.assert_array_equal(np.load(path, allow_pickle=False), array)
        written.append({"file": path.name, "sha256": runtime.sha256(path), "test_indices": indices,
                        "group": group, "codec": codec, "wire_bytes": budget})
    return rows, written


def evaluate(rows):
    table = defaultdict(list)
    for row in rows:
        table[row["group_id"], row["wire_bytes"], row["codec"]].append(row)
    summaries, intervals = [], []
    for (group, budget, codec), sample in sorted(table.items()):
        usable = [row for row in sample if row["fits"]]
        result = {"group": group, "wire_bytes": budget, "codec": codec, "windows": len(sample),
                  "valid_packets": len(usable)}
        for metric in ("coding_global", "coding_roi", "forecast_global", "total_global", "total_roi"):
            result[metric + "_rmse"] = math.sqrt(np.mean([r[metric + "_mse"] for r in usable])) if usable else None
        for metric in ("payload_bytes", "bound", "bits_per_block"):
            numbers = [r[metric] for r in usable if metric in r]
            result["mean_" + metric] = float(np.mean(numbers)) if numbers else None
        result["minimum_zfp_wire_bytes"] = sample[0].get("minimum_wire_bytes")
        result["smallest_sz3_failed_packet"] = min(
            (r["smallest_trial_wire_bytes"] for r in sample if not r["fits"] and "smallest_trial_wire_bytes" in r),
            default=None,
        )
        summaries.append(result)
        if budget != 288 or codec not in NEW_METHODS or not usable:
            continue
        baseline = table[group, budget, REFERENCES[0]]
        matching = {(r["case_id"], r["start_index"]) for r in usable}
        baseline = [r for r in baseline if (r["case_id"], r["start_index"]) in matching]
        paired = {codec: usable, REFERENCES[0]: baseline}
        default = 5 if group.startswith("piv") else 1200 if group.startswith("palm") else 30
        for seconds in (default * 2 / 3, default, default * 1.5):
            intervals.append({
                "group": group, "wire_bytes": budget, "codec": codec, "metric": "coding_global_rmse",
                **bootstrap(paired, codec, REFERENCES[0], "coding_global_mse", seconds),
            })
    return summaries, intervals


def main():
    seed_everything(11, threads=2)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    protocol = {
        "comparison": "The same four-step forecasts and held-out windows are used for all encoders.",
        "primary_weighting": "Encode the same positive, spatially weighted, normalized fields as joint ROI-DCT.",
        "sensitivity_weighting": "Also encode the normalized fields without spatial weights.",
        "packet_bytes": list(BUDGETS), "header_bytes": _HEADER.size,
        "arrangement": "Concatenate the four leads of each component on the slow axis.",
        "zfp": "Single-precision fixed rate at the largest budget-feasible integer bits per block, with 64-bit word alignment.",
        "sz3": "Interpolation-Lorenzo, smallest tested absolute tolerance with a complete decodable stream within the budget.",
        "sz3_bounds": SZ3_BOUNDS, "software": {"zfpy": version("zfpy"), "pysz": version("pysz")},
        "infeasible_packets": "Report coverage and omit infeasible windows from RMSE. Paired intervals use the same windows.",
    }
    runtime.write_json(OUTPUT / "protocol.json", protocol)
    rows, packets = [], []
    for case in INPUT_CASES:
        evaluated, wire = case_rows(case)
        rows.extend(evaluated)
        packets.extend(wire)
    summaries, intervals = evaluate(rows)
    assert len(rows) == 468 * len(BUDGETS) * (len(REFERENCES) + len(NEW_METHODS))
    assert len(summaries) == 5 * len(BUDGETS) * (len(REFERENCES) + len(NEW_METHODS))
    assert sum(len(p["test_indices"]) for p in packets) == sum(r["fits"] for r in rows if r["codec"] in NEW_METHODS)
    with (OUTPUT / "codec_metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    runtime.write_json(OUTPUT / "window_metrics.json", rows)
    runtime.write_json(OUTPUT / "summary.json", {
        "verified": True, "forecast_windows": 468, "metric_records": len(rows),
        "metrics": summaries, "intervals": intervals, "packet_files": packets,
    })
    print(f"Verified {len(summaries)} conditions over 468 identical forecasts.", flush=True)


if __name__ == "__main__":
    main()
