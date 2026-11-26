#!/usr/bin/env python3
"""Evaluate serialization, rate–distortion and physical error at fixed forecasts."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import math
from pathlib import Path
import platform
import sys
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from windlab import runtime

runtime.configure()
import numpy as np
import torch

from windlab.codec_control import BUDGETS, make_codecs
from windlab.data import WindData
from windlab.engine import _restore_model, _window_sets, seed_everything
from windlab.physics import divergence_and_mask


ROOT = runtime.ROOT
STUDY = ROOT / "study/20261123"
OUT = STUDY / "supplement"
CASES = {
    "awesco": ("data/awesco/local.json", "data/awesco/generalization.json", STUDY / "model_awesco"),
    "piv": ("data/piv_cylinder/grid/manifest.json", None, STUDY / "model_piv"),
}
SPECTRUM_EDGES = (1 / 3, 2 / 3)


def safe_path(path):
    resolved = runtime.resolve(path)
    if not resolved.is_relative_to(ROOT):
        raise ValueError("Experiment files must stay inside the study workspace.")
    return resolved


def read_frozen(package):
    export = runtime.read_json(package / "deployment_manifest.json")
    for name, expected in export["files"].items():
        if runtime.sha256(package / name) != expected:
            raise ValueError(f"Frozen export mismatch at {package.name}/{name}")
    config = runtime.read_json(package / "config.json")
    norm = runtime.read_json(package / "normalization.json")
    roi = np.load(package / "roi.npy", allow_pickle=False).astype(bool)
    state = torch.load(package / "model.pt", map_location="cpu", weights_only=True)
    model = _restore_model(state["model_config"])
    model.load_state_dict(state["state"])
    model.bind_codec_id(export["model_sha256"])
    return model.eval(), config, norm, roi, export["model_sha256"]


def dense_forecast(model, history):
    spectrum = model.forecast_spectrum(history).reshape(
        len(history), model.horizon, model.channels, *model.spatial_shape,
    )
    spatial = model._spatial_transform(spectrum, inverse=True) / model.spatial_weight
    return torch.einsum("kh,bkd->bhd", model.cosines, spatial.flatten(2)).reshape_as(spatial)


@torch.inference_mode()
def extract_forecasts(model, windows, file, verify_wire=False):
    shape = (len(windows), model.horizon, model.channels, *model.spatial_shape)
    result = np.lib.format.open_memmap(file, mode="w+", dtype=np.float32, shape=shape)
    native = []
    for offset in range(0, len(windows), 6):
        stop = min(offset + 6, len(windows))
        history = torch.stack([windows[i][0] for i in range(offset, stop)])
        result[offset:stop] = dense_forecast(model, history).numpy()
        if verify_wire:
            # Validate the controlled operating point against the original deployed codec.
            codes = model.encode(history)
            output = [
                model.decode(model.unpack(model.pack(code)))[0].numpy()
                for code in codes
            ]
            native.extend(output)
    result.flush()
    if not np.isfinite(result).all():
        raise FloatingPointError("Fixed forecast contains nonfinite velocity.")
    return result, native


class PhysicalMetrics:
    def __init__(self, data, norm, roi, sqrt_weight):
        if not data.mask.all():
            raise ValueError("The fixed experiment expects a regular all-fluid crop.")
        self.roi = roi
        self.mean = np.asarray(norm["mean"], dtype=np.float64).reshape(-1, *([1] * len(data.shape)))
        self.scale = norm["scale"]
        self.spacing = data.spacing
        self.volume = len(data.shape) == 3 and data.geometry in {"volume", "volume3d"}
        self.weight = sqrt_weight.astype(np.float64)**2
        ny, nx = data.shape[-2:]
        dy, dx = data.spacing[-2:]
        ky = np.fft.fftfreq(ny, dy) / (0.5 / dy)
        kx = np.fft.fftfreq(nx, dx) / (0.5 / dx)
        radius = np.hypot(ky[:, None], kx[None, :]) / np.sqrt(2.)
        band = np.digitize(radius, SPECTRUM_EDGES)
        self.bands = [(band == k) & (radius > 0) for k in range(3)]
        self.taper = np.hanning(ny)[:, None] * np.hanning(nx)[None, :]

    def spectrum(self, field):
        anomalies = (field - field.mean(axis=(-1, -2), keepdims=True)) * self.taper
        power = np.abs(np.fft.fft2(anomalies, axes=(-2, -1), norm="ortho"))**2
        return np.array([power[..., shell].mean() for shell in self.bands])

    def divergence(self, field):
        if self.volume:
            div, _ = divergence_and_mask(torch.from_numpy(field[None]), self.spacing)
            return div.numpy()
        return None

    def for_window(self, forecast, truth):
        return (forecast.astype(np.float64) * self.scale + self.mean, truth.astype(np.float64),
                self.spectrum(truth), self.divergence(truth))

    def row(self, decoded, context):
        forecast, truth, truth_spectrum, truth_divergence = context
        physical = decoded.astype(np.float64) * self.scale + self.mean
        coding = physical - forecast
        forecasting = forecast - truth
        total = physical - truth
        point_shape = (total.shape[0], -1)
        terms = {}
        for name, error in (("coding", coding), ("forecast", forecasting), ("total", total)):
            square = error**2
            terms[f"{name}_global_mse"] = float(square.mean())
            terms[f"{name}_roi_mse"] = float(square[..., self.roi].mean())
            terms[f"{name}_global_mse_by_lead"] = square.reshape(point_shape).mean(axis=1).tolist()
            terms[f"{name}_roi_mse_by_lead"] = square[..., self.roi].reshape(point_shape).mean(axis=1).tolist()
        terms["cross_global_mse"] = float(2 * (coding * forecasting).mean())
        terms["cross_roi_mse"] = float(2 * (coding * forecasting)[..., self.roi].mean())
        terms["coding_weighted_mse"] = float((coding**2 * self.weight).mean() / self.weight.mean())
        terms["spectrum_mismatch"] = float(
            np.abs(self.spectrum(physical) - truth_spectrum).sum() / max(truth_spectrum.sum(), 1e-20)
        )
        energy = .5 * np.sum(physical**2, axis=1).mean()
        truth_energy = .5 * np.sum(truth**2, axis=1).mean()
        terms["mean_kinetic_energy_rel_abs"] = float(abs(energy - truth_energy) / max(truth_energy, 1e-20))
        div = self.divergence(physical)
        if div is not None:
            terms["divergence_mse"] = float(np.mean(div**2))
            terms["truth_divergence_mse"] = float(np.mean(truth_divergence**2))
            terms["divergence_error_mse"] = float(np.mean((div - truth_divergence)**2))
        for region in ("global", "roi"):
            decomposed = sum(terms[f"{term}_{region}_mse"] for term in ("coding", "forecast", "cross"))
            if not math.isclose(decomposed, terms[f"total_{region}_mse"], abs_tol=1e-13, rel_tol=1e-10):
                raise ArithmeticError("Forecast and coding error decomposition did not close.")
        return terms


def timing(codecs, forecast):
    """Warm all methods, then time one message at a time in balanced random order."""
    rng = np.random.default_rng(9182)
    indices = np.unique(np.linspace(0, len(forecast) - 1, min(len(forecast), 24), dtype=int))
    combinations = [(codec, budget) for budget in BUDGETS for codec in codecs]
    records = defaultdict(list)
    for codec, budget in combinations:
        codec.decode(codec.encode(forecast[indices[0]], budget))
    for _ in range(5):
        for i in rng.permutation(indices):
            field = forecast[i]
            for j in rng.permutation(len(combinations)):
                codec, budget = combinations[j]
                t0 = perf_counter_ns()
                packet = codec.encode(field, budget)
                t1 = perf_counter_ns()
                codec.decode(packet)
                t2 = perf_counter_ns()
                records[(codec.name, budget)].append(((t1-t0) / 1e6, (t2-t1) / 1e6))
    return records


def summarise(group, codec, budget, rows, timings):
    info = {"group": group, "codec": codec.name, "wire_bytes": budget, "windows": len(rows)}
    info["decoder_tensor_bytes"] = (codec.decoder_bytes_at(budget)
                                     if not codec.sparse else codec.decoder_bytes)
    for key, value in rows[0].items():
        if isinstance(value, (float, list)) and (
            key.startswith(("coding_", "forecast_", "total_", "cross_", "divergence_", "truth_divergence_"))
            and key != "forecast_time"
            or key in ("spectrum_mismatch", "mean_kinetic_energy_rel_abs")
        ):
            mean = np.mean([row[key] for row in rows], axis=0)
            info[key] = mean.tolist()
            if "_mse" in key and not key.startswith("cross"):
                info[key.replace("_mse", "_rmse")] = np.sqrt(mean).tolist()
    values = np.asarray(timings)
    info["timing_samples"] = len(values)
    info["encode_ms_median"] = float(np.median(values[:, 0]))
    info["decode_ms_median"] = float(np.median(values[:, 1]))
    info["roundtrip_ms_median"] = float(np.median(values.sum(axis=1)))
    info["roundtrip_ms_p95"] = float(np.percentile(values.sum(axis=1), 95))
    return info


def check_data_compatibility(train, other):
    keys = ("spatial_shape", "spacing", "coordinate_origin_zyx", "channels", "dt", "geometry", "units")
    if any(train.spec.get(k) != other.spec.get(k) for k in keys) or not np.array_equal(train.mask, other.mask):
        raise ValueError("A frozen predictor requires the same grid, physical units and spacing.")


def run_case(case, main, external, package):
    seed_everything(11, threads=2)
    directory = OUT / case
    directory.mkdir(parents=True, exist_ok=True)
    model, config, norm, roi, model_sha = read_frozen(safe_path(package))
    data = WindData(safe_path(main))
    if runtime.sha256(data.path) != norm["manifest_sha256"]:
        raise ValueError("The normalizer was fitted with a different training manifest.")
    train, _ = _window_sets(data, config, norm)
    weighted = model.spatial_weight.numpy()
    print(f"{case}: extracting {len(train)} fixed training forecasts", flush=True)
    training, _ = extract_forecasts(model, train, directory / "training_forecast.npy")
    print(f"{case}: fitting three POD projections from training forecasts only", flush=True)
    codecs = make_codecs(training, weighted)
    mc = PhysicalMetrics(data, norm, roi, weighted)
    summaries, all_rows, packet_files, input_meta = [], [], [], []
    max_native_difference = 0.
    for test_data in [data] + ([WindData(safe_path(external))] if external else []):
        check_data_compatibility(data, test_data)
        test = _window_sets(test_data, config, norm, test=True)
        tag = "test" if test_data is data else "external"
        path = directory / f"{tag}_forecast.npy"
        fixed, native = extract_forecasts(model, test, path, verify_wire=True)
        input_meta.append({"source_manifest": str(test_data.path.relative_to(ROOT)),
                           "source_manifest_sha256": runtime.sha256(test_data.path),
                           "forecast_path": path.name, "forecast_sha256": runtime.sha256(path),
                           "windows": len(test)})
        groups = defaultdict(list)
        for i in range(len(test)):
            groups[test.info(i)["group_id"]].append(i)
        for group, indices in groups.items():
            print(f"{case}/{group}: {len(indices)} test windows x {len(codecs)*len(BUDGETS)} byte-matched settings", flush=True)
            group_fixed = fixed[indices]
            times = timing(codecs, group_fixed)
            by_condition = defaultdict(list)
            hashes = [sha256(np.ascontiguousarray(fixed[i]).tobytes()).hexdigest() for i in indices]
            stored = {(codec.name, n): np.empty((len(indices), n), dtype="uint8")
                      for codec in codecs for n in BUDGETS}
            for local, i in enumerate(indices):
                _, truth = test.raw(i)
                context = mc.for_window(fixed[i], truth)
                for codec in codecs:
                    for budget in BUDGETS:
                        key = (codec.name, budget)
                        packet = codec.encode(fixed[i], budget)
                        if len(packet) != budget:
                            raise AssertionError("Actual serialization does not match the budget.")
                        decoded = codec.decode(packet)
                        if codec.name == "joint_roi_dct" and budget == model.wire_bytes:
                            max_native_difference = max(max_native_difference, float(np.max(abs(decoded - native[i]))))
                        stored[key][local] = np.frombuffer(packet, dtype=np.uint8)
                        by_condition[key].append({
                            **test.info(i), "test_manifest": tag, "test_index": i,
                            "forecast_sha256": hashes[local], "codec": codec.name,
                            "wire_bytes": len(packet), **mc.row(decoded, context),
                        })
            for codec in codecs:
                for budget in BUDGETS:
                    key = (codec.name, budget)
                    packets = directory / f"{group}_{codec.name}_{budget}_packets.npy"
                    np.save(packets, stored[key], allow_pickle=False)
                    packet_files.append({"file": packets.name, "sha256": runtime.sha256(packets), "budget": budget,
                                         "windows": len(indices), "group": group, "codec": codec.name})
                    rows = by_condition[key]
                    all_rows.extend(rows)
                    summaries.append(summarise(group, codec, budget, rows, times[key]))
    # Single-precision DCT round trip can change binary16 rounding at exact boundaries.
    if max_native_difference > 0.003:
        raise AssertionError(f"Common-input DCT differs materially from the native deployment: {max_native_difference:.6g}")
    runtime.write_json(directory / "window_metrics.json", all_rows)
    with (directory / "codec_metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    runtime.write_json(directory / "codec_results.json", {
        "verified": True, "case": case, "budgets": list(BUDGETS),
        "method_count": len(codecs), "model_sha256": model_sha,
        "model_package": str(safe_path(package).relative_to(ROOT)),
        "training_windows": len(train), "training_forecast_sha256": runtime.sha256(directory / "training_forecast.npy"),
        "future_dt_seconds": data.dt, "normalization": norm, "predictor_training_manifest": str(data.path.relative_to(ROOT)),
        "shape": list(data.shape), "spacing_m": list(data.spacing),
        "roi_cells": int(roi.sum()), "source_inputs": input_meta,
        "max_original_codec_roundtrip_diff_normalized_at_288": max_native_difference,
        "packet_files": packet_files, "metric_records": len(all_rows), "metrics": summaries,
        "hardware": {"processor": platform.processor(), "python": platform.python_version(),
                     "torch": torch.__version__, "numpy": np.__version__, "torch_threads": torch.get_num_threads()},
    })
    print(f"{case}: validated {len(all_rows)} actual messages and {len(summaries)} rate/codec rows", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=(*CASES, "external_les"), required=True)
    parser.add_argument("--manifest")
    parser.add_argument("--model-package")
    args = parser.parse_args()
    if args.case == "external_les":
        if not args.manifest or not args.model_package:
            parser.error("External LES requires a manifest and a validation-selected frozen model export.")
        run_case(args.case, args.manifest, None, args.model_package)
    else:
        run_case(args.case, *CASES[args.case])


if __name__ == "__main__":
    main()
