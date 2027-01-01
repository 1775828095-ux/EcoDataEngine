"""Reconstruct the two archived PM2.5 candidates before inspecting future observations."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ARCHIVE = Path(__file__).resolve().parents[2] / "docs/validation/downstream/followup/pm6"
KEY = ["year", "site"]
FACTS = KEY + ["aqs", "day", "observed", "background", "idw", "disagreement",
               "train_p90", "high", "large_gap", "background_rmse", "allowance"]


def diagnostic(frame, year, site, held, values, assignments):
    """Keep the original full 60-day denominator even for the peak subset."""
    if len(held) != 60 or not held.grid_time.equals(frame.grid_time.iloc[-60:]):
        raise ValueError("Unexpected evaluation dates")
    training = frame.iloc[:60]
    if training.grid_time.max() >= held.grid_time.min():
        raise ValueError("Training and evaluation overlap")
    cut = training.observed.quantile(.9)
    error = np.abs(held.observed.to_numpy() - held.background.to_numpy())
    scale = np.sqrt(np.mean(error**2))
    allowance = .20 * np.maximum(error, scale)
    excess = np.abs(held.observed.to_numpy() - values) - error
    return pd.DataFrame(dict(
        year=year, site=site, aqs=f"{frame.attrs['sites'][0][0]:09d}",
        day=held.grid_time.dt.strftime("%Y-%m-%d"), observed=held.observed,
        background=held.background, idw=held.idw, disagreement=held.disagreement,
        train_p90=cut, high=held.observed >= cut,
        large_gap=held.disagreement > training.disagreement.quantile(.75),
        background_rmse=scale, allowance=allowance, candidate=values,
        route=assignments, excess=excess, severe=excess > allowance))


def replay(prior, extra, historical, dest):
    from pm25_replay6 import panel, evaluate_arm
    batches = []
    for year, frames, _ in panel(prior, extra, historical):
        for site, frame in enumerate(frames, 1):
            def post(held, values, assignments, tree, delivered):
                if delivered:
                    raise ValueError("Unexpected release in archived run")
                batches.append(diagnostic(frame, year, site, held, values, assignments))

            _, (result,) = evaluate_arm([frame], "auto", "combined", trace=post)
            if result["candidate"]["severe"] != batches[-1].severe.sum():
                raise ValueError("Severity definition differs from the original")
        print(year, len(frames), flush=True)
    pd.concat(batches, ignore_index=True).to_csv(dest, index=False, lineterminator="\n")


def read(path):
    return pd.read_csv(path, dtype={"aqs": str})


def check(merged, archive=ARCHIVE):
    if merged.duplicated(KEY + ["day"]).any():
        raise ValueError("Duplicate day")
    roster = read(archive / "roster.csv").query("role=='target'").set_index(KEY).sort_index()
    groups = merged.groupby(KEY)
    if not groups.size().eq(60).all() or not groups.size().index.equals(roster.index):
        raise ValueError("Different station panel or missing days")
    if (not groups.aqs.nunique().eq(1).all() or not groups.aqs.first().equals(roster.aqs)
            or not groups.day.min().equals(roster.first_evaluation)):
        raise ValueError("Incorrect target or time period")
    if not merged.high.equals(merged.observed >= merged.train_p90):
        raise ValueError("Invalid peak annotation")
    err = (merged.observed - merged.background).abs()
    rmse = np.sqrt(merged.assign(square=err**2).groupby(KEY).square.transform("mean"))
    np.testing.assert_allclose(merged.background_rmse, rmse)
    np.testing.assert_allclose(merged.allowance, .2 * np.maximum(err, rmse))
    for label in ("before", "after"):
        expected = read(archive / (label + ".csv")).set_index(KEY).sort_index()
        candidate = merged[label + "_candidate"]
        excess = (candidate - merged.observed).abs() - err
        np.testing.assert_allclose(merged[label + "_excess"], excess, atol=1e-12)
        if not merged[label + "_severe"].equals(excess > merged.allowance):
            raise ValueError("Severity flag inconsistent with error")
        route = merged[label + "_route"]
        for algorithm, value in (("original_background", "background"), ("idw", "idw")):
            subset = route.eq(algorithm)
            np.testing.assert_allclose(candidate[subset], merged.loc[subset, value])
        np.testing.assert_array_equal(groups[label + "_severe"].sum(), expected.candidate_severe)
        scores = merged.assign(square=(candidate - merged.observed)**2).groupby(KEY).square.mean()
        np.testing.assert_allclose(np.sqrt(scores), expected.candidate_rmse)
    return merged


def compare(before, after, dest):
    left, right = (read(p).sort_values(KEY + ["day"]).reset_index(drop=True) for p in (before, after))
    pd.testing.assert_frame_equal(left[FACTS], right[FACTS], check_exact=True)
    result = check(pd.concat([left[FACTS], left.drop(columns=FACTS).add_prefix("before_"),
                              right.drop(columns=FACTS).add_prefix("after_")], axis=1))
    result.to_csv(dest, index=False, lineterminator="\n")
    print(pd.crosstab(result.before_severe, result.after_severe))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for key, names in (("replay", ("prior", "extra", "historical", "dest")),
                       ("compare", ("before", "after", "dest"))):
        group = modes.add_parser(key)
        for name in names:
            group.add_argument(name, type=Path)
    args = vars(parser.parse_args())
    {"replay": replay, "compare": compare}[args.pop("mode")](**args)
