"""Recompute the post hoc comparisons using whole-cluster paired resampling."""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from sperr import BUDGET, CAL, TEST, FAMILIES, KEY, check_overlap, regenerate, select

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "results"
DRAWS = 10_000
SEED = 20261213
QUANTILES = (0.025, 0.975)


def read_windows(supplement, cohort):
    return pd.read_csv(supplement / "followup" / "results" / (cohort + ".csv.gz"))


def conditional(original, additional):
    """Hold either the calibrated prefix or the calibrated amplitude width fixed."""
    rng = np.random.default_rng(SEED)
    records = []
    for (family, budget), test in additional.groupby(["flow", "B"], sort=True):
        training = original[(original.flow == family) & (original.B == budget)
                            & original.method.str.startswith("m")]
        assert training.cluster.nunique() == 32
        assert set(training.cluster).isdisjoint(test.cluster)
        averages = training.groupby(["m", "p"]).weighted.agg(["count", "mean"])
        assert len(averages) == 20 and averages["count"].eq(384).all()
        m0, p0 = averages["mean"].idxmin()

        candidates = test[test.method.str.startswith("m")].pivot(
            index=["cluster", "issue"], columns=["m", "p"], values="weighted")
        cases = test[test.method == "joint"].set_index(["cluster", "issue"]).sort_index()
        assert candidates.shape == (192, 20) and candidates.index.equals(cases.index)
        assert np.isfinite(candidates.to_numpy()).all()
        assert set(cases.index.get_level_values("issue")) == set(range(5, 17))
        assert cases.groupby(level=0).size().eq(12).all()
        joint = cases.weighted.to_numpy()
        np.testing.assert_allclose(candidates.min(axis=1), joint, rtol=1e-7, atol=1e-10)

        # Every arm sees the same trajectory indices in a given bootstrap draw.
        picks = rng.integers(0, 16, (DRAWS, 16))

        def bootstrap(values):
            per_trajectory = np.asarray(values).reshape(16, 12).mean(axis=1)
            return np.sqrt(per_trajectory[picks].mean(axis=1))

        alternatives = {
            "binary16": candidates.xs(16, level=1, axis=1).min(axis=1),
            "fixed": candidates[m0, p0],
            "vary m": candidates.xs(p0, level=1, axis=1).min(axis=1),
            "vary p": candidates[m0].min(axis=1),
            "m2 p10": candidates[2, 10],
        }
        for label, ref in alternatives.items():
            estimates = 100 * (1 - bootstrap(joint) / bootstrap(ref))
            gain = 100 * (1 - np.sqrt(joint.mean() / ref.mean()))
            lo, hi = np.quantile(estimates, QUANTILES)
            records.append((family, budget, m0, p0, label, np.sqrt(ref.mean()),
                            np.sqrt(joint.mean()), gain, lo, hi))
    return pd.DataFrame(records, columns=[
        "flow", "budget", "fixed_m", "fixed_p", "alternative",
        "alt_rmse", "joint_rmse", "gain_pct", "lo", "hi"])


def paired(data, control, rng):
    """Resample cluster sums within each stratum and divide by resampled counts."""
    keys = ["stratum", "cluster", "window"]
    left = data[data.method == "joint"].set_index(keys).sort_index()
    right = data[data.method == control].set_index(keys).sort_index()
    assert left.index.is_unique and left.index.equals(right.index)
    assert data.flow.nunique() == 1
    metrics = ["weighted"] if control == "sperr" else ["weighted", "total", "disp", "position"]
    for metric in metrics:
        if left[metric].isna().all() and right[metric].isna().all():
            continue
        assert left[metric].notna().all() and right[metric].notna().all()
    metrics = [m for m in metrics if left[m].notna().all()]
    frame = pd.concat([left[metrics], right[metrics]], axis=1)
    frame["count"] = 1
    sums = frame.groupby(level=[0, 1], sort=True).sum()
    draws = np.zeros((DRAWS, sums.shape[1]))
    for _, group in sums.groupby(level=0, sort=True):
        n = len(group)
        draws += rng.multinomial(n, [1 / n] * n, DRAWS) @ group.to_numpy()
    joint, ref = np.split(np.sqrt(draws[:, :-1] / draws[:, -1:]), 2, axis=1)
    point = np.sqrt(left[metrics].mean().to_numpy())
    baseline = np.sqrt(right[metrics].mean().to_numpy())
    for k, metric in enumerate(metrics):
        lo, hi = np.quantile((joint - ref)[:, k], QUANTILES)
        low_pct, high_pct = np.quantile((1 - joint / ref)[:, k] * 100, QUANTILES)
        yield (metric, 1, len(left), len(sums), baseline[k], point[k], point[k] - baseline[k],
               lo, hi, (1 - point[k] / baseline[k]) * 100, low_pct, high_pct)


def comparisons(supplement, additional, calibration, test):
    """Compute flow-specific comparisons at 288 bytes and the matched SPERR control."""
    rng = np.random.default_rng(SEED)
    records, layouts = [], []
    for cohort in ("external", "source"):
        table = read_windows(supplement, cohort)
        use = table[(table.B == BUDGET) & table.method.isin(["joint", "enum16"])]
        for name, group in use.groupby("flow", sort=True):
            for values in paired(group, "enum16", rng):
                records.append((name, "enum16", *values))

    fixed = select(calibration, supplement)
    assert not test.duplicated(KEY).any()
    assert set(test.trajectory) == set(range(1129, 1145))
    assert set(test.trajectory).isdisjoint(calibration.trajectory)
    assert len(test) == 192 * sum(len(fixed[x]) for x in FAMILIES)
    for family in FAMILIES:
        base = additional[(additional.flow == family) & (additional.B == BUDGET)
                          & (additional.method == "joint")].copy()
        assert len(base) == 192
        for k, (mode, weight) in enumerate(fixed[family]):
            def matching(frame):
                return frame[(frame.flow == family) & (frame.layout == mode)
                             & (frame.weight == weight)]

            scores = matching(test).rename(columns={"trajectory": "cluster"})
            assert len(scores) == 192 and scores.weighted.notna().all()
            matched = base.merge(scores, on=["cluster", "flow", "issue"], validate="one_to_one",
                                 suffixes=("", "_sperr"), sort=False)
            assert np.array_equal(matched.window, base.window)
            rmse = np.sqrt(matched.weighted_sperr.mean())
            coding = np.sqrt(matched.weighted.mean())
            layouts.append((family, BUDGET, mode, weight, k == 0, k == len(fixed[family]) - 1,
                            np.sqrt(matching(calibration).weighted.mean()), rmse, coding,
                            100 * (1 - coding / rmse)))
            if k == 0:
                alt = base.copy()
                alt["method"] = "sperr"
                alt["weighted"] = matched.weighted_sperr.to_numpy()
                for values in paired(pd.concat([base, alt]), "sperr", rng):
                    records.append((family, "sperr_align", *values))

    effects = pd.DataFrame(records, columns=[
        "case", "control", "metric", "nf", "windows", "clusters", "ref", "joint",
        "change", "lo", "hi", "gain", "gainlo", "gainhi"])
    options = pd.DataFrame(layouts, columns=[
        "flow", "budget", "layout", "weight", "matched_choice", "mixed_choice",
        "calibration_rmse", "test_rmse", "joint_rmse", "gain_pct"])
    return effects, options


def check(frame, name):
    expected = pd.read_csv(ARCHIVE / name)
    pd.testing.assert_frame_equal(frame, expected, check_dtype=False, check_exact=False,
                                  rtol=2e-9, atol=2e-10)
    print(f"Matched {name}, {len(frame):,} records.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", required=True, type=Path, help="Empty output directory")
    ap.add_argument("--raw", type=Path, help="Regenerate SPERR scores from the full run's raw directory")
    ap.add_argument("--supplement", type=Path, default=HERE.parent / "supplement",
                    help="The extracted supplement directory")
    args = ap.parse_args()
    if not __debug__:
        ap.error("Use Python with assertions enabled.")
    work = args.work.resolve()
    support = args.supplement.resolve()
    if work.is_relative_to(HERE) or work.is_relative_to(support):
        ap.error("Choose a work directory outside analysis and supplement.")
    if work.exists() and any(work.iterdir()):
        ap.error("Use an empty work directory.")
    work.mkdir(parents=True, exist_ok=True)
    for key in ("TEMP", "TMP", "TMPDIR", "MPLCONFIGDIR", "XDG_CACHE_HOME"):
        os.environ[key] = str(work)

    original = read_windows(support, "original")
    additional = read_windows(support, "additional")
    controls = conditional(original, additional)
    inputs = ARCHIVE
    if args.raw:
        regenerate(support, args.raw.resolve(), work)
        inputs = work
    cal = pd.read_csv(inputs / CAL)
    test = pd.read_csv(inputs / TEST)
    if args.raw:
        check(cal, CAL)
        check(test, TEST)
    check_overlap(support, cal)
    effects, choices = comparisons(support, additional, cal, test)
    for filename, result in (("conditional_comparisons.csv", controls),
                             ("posthoc.csv", effects), ("sperr_choices.csv", choices)):
        result.to_csv(work / filename, index=False)
        check(result, filename)
    print("All matched-sampling, conditional and paired checks passed.")


if __name__ == "__main__":
    main()
