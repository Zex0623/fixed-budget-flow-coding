"""Repeat the common 288-byte encoder comparison with three archived fits."""
from __future__ import annotations

from collections import defaultdict
import math

from run_codec_statistics import CASES, GROUPS, RESULTS, STUDY, WINDOW_FIELDS, holm, paired, pooled_rmse, write_csv
from run_codec_control import OUT, PhysicalMetrics, dense_forecast, read_frozen, safe_path
from run_temporal_controls import blend_features, fit_blend, physical_lead_candidates
from windlab import runtime
from windlab.codec_control import TransformCodec
from windlab.data import WindData
from windlab.engine import _restore_model, _window_sets, seed_everything

import numpy as np
import torch

SEEDS = (11, 29, 47)
SUITES = {"awesco": "awesco_primary_20261123",
          "external_les": "palm_supplement",
          "piv": "piv_primary_20261123"}
METHODS = ("spectral_calibration", "leadwise_ridge", "frozen_advection")
RATE = 288


def models_for_suite(case, frozen, contract):
    suite = runtime.ROOT / "runs" / SUITES[case]
    selection = runtime.read_json(suite / "selected_on_validation.json")
    assert not selection["test_outcomes_used"] and selection["wire_budget"] == RATE
    models = {}
    for seed in SEEDS:
        run = suite / f"{selection['method']}_r{selection['latent_dim']}_s{seed}"
        fitted = runtime.read_json(run / "training_summary.json")
        assert runtime.read_json(run / "normalization.json") == contract["normalization"]
        if seed == 11:
            assert fitted["model_sha256"] == contract["model_sha256"]
            models[seed] = frozen
        else:
            state_file = run / fitted["model_file"]
            assert runtime.sha256(state_file) == fitted["model_sha256"]
            checkpoint = torch.load(state_file, map_location="cpu", weights_only=True)
            model = _restore_model(checkpoint["model_config"])
            model.load_state_dict(checkpoint["state"])
            for name in ("cosines", "spatial_weight", "velocity_mean", "velocity_scale"):
                torch.testing.assert_close(getattr(model, name), getattr(frozen, name), rtol=0, atol=0)
            for name in ("history", "transport", "predictor", "spacing", "dt"):
                assert getattr(model, name) == getattr(frozen, name)
            models[seed] = model.eval()
    return models


@torch.inference_mode()
def replay():
    rows = []
    for case in CASES:
        directory = OUT / case
        contract = runtime.read_json(directory / "codec_results.json")
        frozen, config, norm, roi, proof = read_frozen(safe_path(contract["model_package"]))
        assert proof == contract["model_sha256"]
        fits = models_for_suite(case, frozen, contract)
        source = WindData(safe_path(contract["predictor_training_manifest"]))
        assert runtime.sha256(source.path) == norm["manifest_sha256"]
        train, _ = _window_sets(source, config, norm)
        weight = frozen.spatial_weight.numpy()
        regression = fit_blend(frozen, train, weight)
        for item in contract["source_inputs"]:
            data = WindData(safe_path(item["source_manifest"]))
            path = directory / item["forecast_path"]
            assert runtime.sha256(data.path) == item["source_manifest_sha256"]
            assert runtime.sha256(path) == item["forecast_sha256"]
            saved = np.load(path, mmap_mode="r", allow_pickle=False)
            windows = _window_sets(data, config, norm, test=True)
            assert len(saved) == len(windows) == item["windows"]
            shape = saved.shape[1:]
            joint = TransformCodec("joint_roi_dct", shape, weight, "dct", True)
            metrics = PhysicalMetrics(data, norm, roi, weight)
            for i in range(0, len(windows), 8):
                stop = min(i+8, len(windows))
                history = torch.stack([windows[local][0] for local in range(i, stop)])
                anchor, x = blend_features(physical_lead_candidates(frozen, history))
                leadwise = anchor + np.einsum("bhcnp,hcp->bhcn", x, regression, optimize=True)
                dense = {seed: dense_forecast(model, history).numpy() for seed, model in fits.items()}
                np.testing.assert_allclose(dense[11], saved[i:stop], rtol=5e-6, atol=5e-6)
                for b, index in enumerate(range(i, stop)):
                    _, truth = windows.raw(index)
                    info = windows.info(index)
                    meta = {key: info[key] for key in WINDOW_FIELDS}
                    options = (("leadwise_ridge", 0, leadwise[b].reshape(shape)),
                               ("frozen_advection", 0, anchor[b].reshape(shape)),
                               ("spectral_calibration", 11, saved[index]),
                               ("spectral_calibration", 29, dense[29][b]),
                               ("spectral_calibration", 47, dense[47][b]))
                    for method, seed, forecast in options:
                        packet = joint.encode(forecast, RATE)
                        assert len(packet) == RATE
                        reconstruction = joint.decode(packet)
                        values = metrics.row(reconstruction, metrics.for_window(forecast, truth))
                        keys = ("forecast_global_mse", "forecast_global_mse_by_lead", "coding_global_mse",
                                "coding_global_mse_by_lead", "total_global_mse", "total_roi_mse",
                                "total_global_mse_by_lead", "cross_global_mse")
                        row = {**meta, "method": method, "seed": seed, "wire_bytes": RATE,
                               **{key: values[key] for key in keys}}
                        for stage in ("forecast", "coding", "total"):
                            row[f"{stage}_lead4_mse"] = row[f"{stage}_global_mse_by_lead"][-1]
                        row["cross_lead4_mse"] = row["total_lead4_mse"] - row["forecast_lead4_mse"] - row["coding_lead4_mse"]
                        rows.append(row)
            print(f"{case}/{path.stem}: {len(windows)} windows evaluated with all three seeds", flush=True)
    assert len(rows) == 468 * 5
    return rows


def analyze(rows):
    arms = defaultdict(list)
    for row in rows:
        arms[row["group_id"], row["method"], row["seed"]].append(row)
    summary, contrasts = [], []
    for group, (windows, block, scale) in GROUPS.items():
        controls = {method: arms[group, method, 0] for method in METHODS[1:]}
        spectra = {seed: arms[group, METHODS[0], seed] for seed in SEEDS}
        brief = [*spectra.values(), *controls.values()]
        for records in brief:
            assert len(records) == windows
            summary.append({
                "group": group, "method": records[0]["method"], "seed": records[0]["seed"],
                "windows": len(records), "velocity_unit": "mm/s" if scale != 1 else "m/s",
                **{key.replace("_mse", "_rmse"): pooled_rmse(records, key) * scale for key in
                   ("forecast_global_mse", "coding_global_mse", "total_global_mse", "total_roi_mse",
                    "forecast_lead4_mse", "coding_lead4_mse", "total_lead4_mse")},
                **{key: math.fsum(r[key] for r in records) / len(records) * scale**2
                   for key in ("cross_global_mse", "cross_lead4_mse")},
            })
        for seed, records in spectra.items():
            for name, base in controls.items():
                for endpoint in ("total_global_mse", "total_lead4_mse"):
                    for duration in (block * 2/3, block, block * 1.5):
                        result = paired(records, base, endpoint, duration, test=duration == block)
                        for key in ("method_rmse", "reference_rmse", "difference", "ci95_low", "ci95_high"):
                            if result[key] is not None:
                                result[key] *= scale
                        contrasts.append({"group": group, "method": METHODS[0], "seed": seed, "reference": name,
                                          "family": "common_encoder_predictors",
                                          "endpoint": endpoint.replace("_mse", "_rmse"),
                                          "default_block": duration == block, **result})
    holm(contrasts)
    return summary, contrasts


def main():
    seed_everything(11, threads=2)
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = replay()
    summary, contrasts = analyze(rows)
    # The representative seed must reproduce the prior comparison at the published precision.
    prior = runtime.read_json(STUDY / "temporal_controls/summary.json")["coding_and_forecast_metrics"]
    names = dict(zip(METHODS, ("joint_roi_dct", "leadwise_ridge", "frozen_advection"), strict=True))
    for row in summary:
        if row["seed"] not in (0, 11):
            continue
        target, = (item for item in prior if item["group"] == row["group"]
                   and item["method"] == names[row["method"]] and item["wire_bytes"] == RATE)
        scale = GROUPS[row["group"]][2]
        assert math.isclose(row["total_global_rmse"] / scale, target["total_global_rmse"], rel_tol=2e-6)
    runtime.write_json(RESULTS / "predictor_seed_windows.json", rows)
    write_csv(RESULTS / "predictor_seed_summary.csv", summary)
    write_csv(RESULTS / "predictor_seed_intervals.csv", contrasts)
    runtime.write_json(RESULTS / "predictor_seed_summary.json", {"summary": summary, "contrasts": contrasts})
    print("Verified same-encoder three-seed results against the original seed-11 study.", flush=True)


if __name__ == "__main__":
    main()

