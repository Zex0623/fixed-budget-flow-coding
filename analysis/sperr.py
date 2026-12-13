"""Matched-sampling SPERR sensitivity analysis at 288 bytes per packet."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

FAMILIES = ("NS-BB", "NS-SVS")
BUDGET = 288
KEY = ["flow", "trajectory", "issue", "layout", "weight"]
CAL = "sperr_audit_cal.csv.gz"
TEST = "sperr_audit_test.csv"


def load_codecs(supplement, work):
    # The scientific comparison scripts parse arguments during import.
    # Only their array layouts and in-memory codec functions are needed here.
    path = supplement / "scientific"
    prior = supplement.parent / "prior/v1.1.0/WindField_Code_Data_Results.zip"
    saved_args = sys.argv
    try:
        sys.path.insert(0, str(path))
        sys.argv = ["matched_sampling", str(prior), "--work", str(work / "scratch"),
                    "--out", str(work)]
        import run_scientific as core
        import run_sensitivity as layouts
        import run_axes as axes
        for module in (core, layouts, axes):
            if Path(module.__file__).resolve().parent != path.resolve():
                raise ImportError("Unexpected codec module path")
        return core, layouts, axes
    finally:
        sys.path.pop(0)
        sys.argv = saved_args


def read_arrays(supplement, raw, name):
    manifest = json.loads((supplement / "multi" / (name + "_manifest.json")).read_text("utf8"))
    keys = ("family", "trajectory", "issue", "forecast", "weight", "scale", "speed")
    with np.load(raw / (name + ".npz"), allow_pickle=False) as f:
        data = {key: f[key] for key in keys}
    for key, values in data.items():
        digest = hashlib.sha256(values.tobytes()).hexdigest()
        if digest != manifest["arrays"][key]["sha256"]:
            raise ValueError(f"{name} array differs from the recorded inputs: {key}")
    return data


def score(forecast, layout, weight, root_weight, scale, speed, codecs):
    """Return weighted squared coding error for the complete decoded payload."""
    core, layouts, axes = codecs
    root = root_weight if weight == "weighted" else np.ones_like(root_weight)
    x = forecast * root
    if layout in core.PLAN["layouts"]:
        component_first = layout == "component-major"
        arranged = x.transpose(1, 0, 2, 3) if component_first else x
        block = np.ascontiguousarray(arranged, dtype="f4").reshape(core.SHAPE)
        packets = layouts.streams(block, "sperr", [BUDGET], False)
        if BUDGET not in packets:
            return np.nan
        payload, decoded, _, _ = packets[BUDGET]
        assert len(payload) <= BUDGET
        y = (decoded.reshape(2, 4, 24, 32).transpose(1, 0, 2, 3)
             if component_first else decoded.reshape(x.shape))
    else:
        module = axes if layout in axes.SHAPES else layouts
        aux, blocks = module.arrange(x, layout)
        allowance = (BUDGET - len(aux)) // len(blocks)
        parts = [layouts.streams(a, "sperr", [allowance], layout.endswith("swap"))
                 for a in blocks]
        if any(allowance not in p for p in parts):
            return np.nan
        lengths = [len(p[allowance][0]) for p in parts]
        assert len(set(lengths)) == 1 and sum(lengths) + len(aux) <= BUDGET
        y = module.recover([p[allowance][1] for p in parts], layout, aux)
    assert y.shape == forecast.shape and np.isfinite(y).all()
    delta = (y / root).astype("f8") - forecast.astype("f8")
    error = delta**2 * (scale * 1000 / speed)**2
    weights = root_weight.astype("f8")**2
    return (error * weights).mean() / weights.mean()


def evaluate(supplement, raw, name, options, codecs):
    data = read_arrays(supplement, raw, name)
    rows = []
    for i, forecast in enumerate(data["forecast"]):
        if i % 128 == 0:
            print(name, i, "of", len(data["forecast"]), flush=True)
        flow = str(data["family"][i])
        for layout, weight in options[flow]:
            loss = score(forecast, layout, weight, data["weight"],
                         float(data["scale"]), data["speed"][i], codecs)
            rows.append((flow, data["trajectory"][i], data["issue"][i], layout, weight, loss))
    return pd.DataFrame(rows, columns=KEY + ["weighted"])


def select(calibration, supplement):
    """Freeze a complete configuration per family using only original trajectories."""
    assert len(calibration) == 768 * 36 and not calibration.duplicated(KEY).any()
    assert set(calibration.flow) == set(FAMILIES)
    assert set(calibration.trajectory) == set(range(1145, 1177))
    assert set(calibration.issue) == set(range(5, 17))
    totals = calibration.groupby(["flow", "layout", "weight"]).weighted.agg(
        attempted="size", decoded="count", mse="mean").reset_index()
    assert len(totals) == 72 and totals.attempted.eq(384).all()
    candidates = totals[totals.decoded == 384].sort_values(["mse", "layout", "weight"])
    chosen = candidates.groupby("flow").head(1)
    assert len(chosen) == 2
    original = pd.read_csv(supplement / "scientific/results/best_complete.csv")
    original = original[(original.method == "sperr") & (original.budget == BUDGET)]
    assert len(original) == 2
    ordered = pd.concat([chosen, original])
    return {flow: list(dict.fromkeys((row.layout, row.weight)
                                     for row in ordered.itertuples() if row.flow == flow))
            for flow in FAMILIES}


def regenerate(supplement, raw, work):
    codecs = load_codecs(supplement, work)
    core, layouts, axes = codecs
    designs = list(core.PLAN["layouts"]) + list(layouts.SHAPES) + list(axes.SHAPES)
    options = [(design, weight) for design in designs for weight in core.PLAN["weights"]]
    assert len(set(options)) == 36
    cal = evaluate(supplement, raw, "original", dict.fromkeys(FAMILIES, options), codecs)
    cal.to_csv(work / CAL, index=False, compression={"method": "gzip", "mtime": 0})
    frozen = select(cal, supplement)
    print("Configurations fixed before evaluating additional forecasts", frozen, flush=True)
    test = evaluate(supplement, raw, "additional", frozen, codecs)
    test.to_csv(work / TEST, index=False)


def check_overlap(supplement, cal):
    """Compare the 64 common forecasts against archived mixed-stride runs."""
    original = supplement / "scientific/results"
    names = ("windows", "sensitivity_windows", "axis_windows")
    base = pd.concat(pd.read_csv(original / (n + ".csv.gz")) for n in names)
    subset = base[(base.method == "sperr") & (base.budget == BUDGET)
                  & (base.spatial_stride == 2) & (base.temporal_stride == 1)]
    paired = cal[cal.issue == 10].merge(subset, on=["flow", "trajectory", "layout", "weight"],
                                       validate="one_to_one")
    assert len(paired) == 2304
    np.testing.assert_allclose(paired.weighted_x, paired.weighted_y, rtol=1e-9, atol=1e-10)
    print("Matched 2,304 original configuration scores at forecast origin 10.")
