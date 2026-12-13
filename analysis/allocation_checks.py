"""Recompute post hoc allocation controls from the archived 288-byte errors."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "results"
DRAWS = 10_000
SEED = 20261213
BUDGET = 288
FORMAT = r"m[1-4]p(?:6|8|10|12|16)"


def windows(folder, cohort):
    df = pd.read_csv(folder / f"{cohort}.csv.gz")
    return df[df.B == BUDGET].copy()


def wake_controls(external):
    """Resample all methods and all windows of each drawn cluster together."""
    rng = np.random.default_rng(SEED)
    metrics = ["weighted", "disp", "position", "total"]
    keys = ["stratum", "cluster", "window"]
    rows = []
    for flow, data in external.groupby("flow", sort=True):
        table = data.pivot(index=keys, columns="method", values=metrics).sort_index()
        assert np.isfinite(table.to_numpy()).all()
        groups = table.groupby(level=[0, 1], sort=True)
        sums = groups.sum()
        sums["n"] = groups.size()
        expected = {"airfoil": (870, 214), "cylinder": (144, 48), "shear": (288, 8)}
        assert (len(table), len(sums)) == expected[flow]
        totals = []
        for _, stratum in sums.groupby(level=0, sort=True):
            n = len(stratum)
            indices = rng.integers(0, n, (DRAWS, n))
            counts = np.zeros((DRAWS, n), dtype="int16")
            np.add.at(counts, (np.arange(DRAWS)[:, None], indices), 1)
            totals.append(counts @ stratum.to_numpy())
        pooled = sum(totals)
        draws = pd.DataFrame(
            np.sqrt(pooled[:, :-1] / pooled[:, -1:]), columns=table.columns
        )
        point = np.sqrt(table.mean())
        for ref in ["enum16", "fixed8", "four"]:
            for metric in metrics:
                joint, base = point[metric, "joint"], point[metric, ref]
                delta = draws[metric, "joint"] - draws[metric, ref]
                gain = (1 - draws[metric, "joint"] / draws[metric, ref]) * 100
                rows.append([
                    flow, ref, metric, len(table), len(sums), base, joint,
                    (1 - joint / base) * 100, *gain.quantile([0.025, 0.975]),
                    joint - base, *delta.quantile([0.025, 0.975]),
                ])
    return pd.DataFrame(rows, columns=[
        "flow", "ref", "metric", "windows", "blocks", "ctrl", "joint", "gain",
        "gain_lo", "gain_hi", "delta", "lo", "hi",
    ])


def allocation_table(data, n):
    table = data.pivot(index=["cluster", "issue"], columns="method", values="weighted")
    candidates = table.filter(regex=f"^{FORMAT}$")
    assert candidates.shape == (n * 12, 20)
    assert np.isfinite(table.to_numpy()).all()
    assert set(data.issue) == set(range(5, 17))
    assert table.groupby(level=0).size().eq(12).all()
    np.testing.assert_allclose(table.joint, candidates.min(axis=1), atol=1e-10, rtol=1e-10)
    return table


def trajectories(original, additional):
    """Select both controls on original trajectories before scoring the others."""
    cal = pd.read_csv(ARCHIVE / "sperr_audit_cal.csv.gz")
    test = pd.read_csv(ARCHIVE / "sperr_audit_test.csv")
    keys = ["layout", "weight"]
    rows = []
    for flow, data in additional.groupby("flow", sort=True):
        train = allocation_table(original[original.flow == flow], 32)
        fixed = train.filter(regex=f"^{FORMAT}$").mean().idxmin()
        scores = cal[cal.flow == flow].pivot(
            index=["trajectory", "issue"], columns=keys, values="weighted"
        )
        assert scores.shape == (384, 36) and scores.index.equals(train.index)
        layout, weight = scores.dropna(axis=1).mean().idxmin()
        selected = test[(test.flow == flow) & (test.layout == layout) & (test.weight == weight)]
        control = selected.set_index(["trajectory", "issue"]).weighted.sort_index()
        table = allocation_table(data, 16)
        assert not set(original[original.flow == flow].cluster) & set(data.cluster)
        assert control.index.equals(table.index) and np.isfinite(control).all()
        table["sperr"] = control
        errors = np.sqrt(table.mean())
        by_traj = table.groupby(level=0).mean()
        saving = by_traj[fixed] - by_traj.joint
        assert saving.min() >= -1e-10
        print(f"{flow}: {fixed}, SPERR {layout} {weight}, 192 forecasts, 20 formats.")
        print(f"  RMSE reduction vs fixed: {100 * (1 - errors.joint / errors[fixed]):.4f}%")
        for name in (fixed, "joint"):
            print(f"  {name} vs SPERR: {100 * (1 - errors[name] / errors.sperr):.4f}% lower RMSE")
        print(f"  Joint lower than SPERR on {(by_traj.joint < by_traj.sperr).sum()}/16 trajectories.")
        print(f"  Joint lower than fixed on {(saving > 1e-10).sum()}/16 trajectories.")
        print(f"  Top three share of MSE savings: {100 * saving.nlargest(3).sum() / saving.sum():.4f}%")
        result = by_traj[[fixed, "sperr", "joint", "enum16"]].rename(columns={fixed: "calibrated"})
        result["flow"] = flow
        result["control"] = fixed
        rows.append(result)
    return pd.concat(rows).reset_index()


def source_cases(data):
    cases = data[data.method.isin(["enum16", "joint"])]
    ids = ["flow", "stratum", "cluster", "window"]
    assert cases.pivot(index=ids, columns="method", values="weighted").notna().all().all()
    means = cases.groupby(["flow", "method"])[["weighted", "coding", "total"]].mean()
    result = np.sqrt(means)
    weighted = result.weighted.unstack()
    print("Weighted coding RMSE reductions relative to binary16 (%):")
    print(((1 - weighted.joint / weighted.enum16) * 100).round(4).to_string())
    return result.reset_index()


def seed_check(folder):
    """Verify summary RMSE against pooled squared errors in the mixed-stride run."""
    keys = ["flow", "seed", "predictor"]
    per_window = pd.read_csv(folder / "seed_windows.csv.gz")
    summary = pd.read_csv(folder / "seed_summary.csv")
    raw = per_window[(per_window.budget == BUDGET) & (per_window.arm == "joint")]
    assert not raw.duplicated(keys + ["window"]).any()
    pooled = np.sqrt(raw.groupby(keys).total.mean())
    selected = summary[(summary.budget == BUDGET) & (summary.arm == "joint")]
    expected = selected.set_index(keys).total.sort_index()
    pd.testing.assert_series_equal(pooled, expected, rtol=2e-9, atol=2e-10)
    table = selected.pivot(index=["flow", "seed"], columns="predictor", values="total")
    assert table[["full", "static"]].notna().all().all()
    table["full_minus_static"] = table.full - table.static
    print("Seeds with higher RMSE after enabling the correction (out of three):")
    print(table.full_minus_static.gt(0).groupby(level=0).sum().to_string())
    return table.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path, help="Empty output directory")
    parser.add_argument("--supplement", type=Path, default=HERE.parent / "supplement")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use Python with assertions enabled.")
    work, supplement = args.work.resolve(), args.supplement.resolve()
    if work.is_relative_to(HERE) or work.is_relative_to(supplement):
        parser.error("Choose an output folder outside analysis and supplement.")
    if work.exists() and (not work.is_dir() or any(work.iterdir())):
        parser.error("Use an empty output folder.")
    work.mkdir(parents=True, exist_ok=True)
    for key in ("TEMP", "TMP", "TMPDIR", "MPLCONFIGDIR", "XDG_CACHE_HOME"):
        os.environ[key] = str(work)
    folder = supplement / "followup" / "results"
    controls = wake_controls(windows(folder, "external"))
    print("Displacement differences relative to eight-bit amplitudes:")
    print(controls.query("metric == 'disp' and ref == 'fixed8'")[["flow", "delta", "lo", "hi"]].to_string(index=False))
    results = {
        "wake_controls.csv": controls,
        "per_trajectory.csv": trajectories(windows(folder, "original"), windows(folder, "additional")),
        "source_comparison.csv": source_cases(windows(folder, "source")),
        "predictor_seeds.csv": seed_check(folder),
    }
    for name, frame in results.items():
        frame.columns.name = None
        frame.to_csv(work / name, index=False)
        pd.testing.assert_frame_equal(frame, pd.read_csv(ARCHIVE / name), check_dtype=False,
                                      check_exact=False, rtol=2e-9, atol=2e-10)
        print(f"Matched {name}, {len(frame)} records.")


if __name__ == "__main__":
    main()
