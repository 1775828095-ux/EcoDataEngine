"""Post-run PM2.5 diagnostics. No proposal or release code imports this module."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ecodata.algorithms.paired_station_search import correction_coefficients
from ecodata.desktop.station_recommendation import RATIO
from pm25_midyear8 import ROOT, match, read_monitor
from pm25_replay8 import panel, reserve


PERIODS = ("pm25mid", "back1", "earlier", "back3", "older", "back5", "back6")


def rmse(error):
    return np.sqrt(np.mean(np.square(error)))


def bound(errors, cap):
    """Even with perfect hindsight, a move <= cap leaves at least this RMSE."""
    if (not np.isfinite(cap) or cap < 0 or np.ndim(errors) != 1
            or not len(errors) or not np.isfinite(errors).all()):
        raise ValueError("Invalid PM2.5 error or adjustment ceiling")
    return rmse(np.maximum(np.abs(errors) - cap, 0.))


def estimate(run, frames, expected):
    records = pd.read_csv(run / "stages.csv", dtype={"aqs": str})
    if run.name in PERIODS:
        sites = pd.read_csv(run / "sites.csv", dtype={"aqs": str})
        sites = sites[sites.included].rename(columns={"confirm": "first_confirmation",
                "first_test": "first_evaluation", "days": "paired_days"})
        keys = ["year", "site", "aqs"]
        joined = records.merge(sites, on=keys, validate="1:1", suffixes=("", "_site"))
    else:
        roster = pd.read_csv(run / "roster.csv", dtype={"aqs": str})
        joined = records.merge(roster[roster.role == "target"], on=["year", "site", "aqs"], validate="1:1")
        joined = joined.merge(pd.read_csv(run / "sites.csv"), on=["year", "site"], validate="1:1")
        if run.name == "pm25main" and not joined.sealed_check.eq("OK").all():
            raise ValueError("Missing sealed labels check")
    if len(joined) != expected or not joined.aqs.is_unique or len(records) != expected:
        raise ValueError("Incomplete station panel")
    by_id, seen = joined.set_index("aqs"), set()
    for frame in frames:
        key = f"{frame.attrs['sites'][0][0]:09d}"
        row = by_id.loc[key]
        if (key in seen or len(frame) != row.paired_days
                or str(frame.grid_time.iloc[-120].date()) != row.first_confirmation
                or str(frame.grid_time.iloc[-60].date()) != row.first_evaluation):
            raise ValueError("Wrong roster or confirmation panel")
        seen.add(key)
        if pd.isna(row.rescue_limit):
            continue
        review = frame.iloc[-120:-60]
        obs, base = (review[k].to_numpy(float) for k in ("observed", "background"))
        controls = {"original_background": base, "idw": review.idw.to_numpy(float),
                    RATIO: base * correction_coefficients(frame.iloc[:60])[1]}
        candidates = [k for k, v in controls.items()
                      if np.isclose(rmse(v - obs), row.review_global, rtol=1e-10, atol=1e-10)]
        if not candidates or row.get("control", candidates[0]) not in candidates:
            raise ValueError(f"Wrong uniform reference for {run.name}/{key}")
        control = row.get("control", "|".join(candidates))
        floor = bound(base - obs, row.rescue_limit)
        if row.rescue == "frozen" and row.review_dynamic + 1.e-9 < floor:
            raise ValueError("Frozen rescue contradicts its own bound")
        yield dict(panel=run.name, year=row.year, aqs=key, control=control, outcome=row.rescue, cap=row.rescue_limit,
                   minimum_possible_rmse=floor, uniform_rmse=row.review_global,
                   impossible_to_beat_uniform=floor >= row.review_global,
                   frozen_rescue_rmse=row.review_dynamic if row.rescue == "frozen" else None,
                   verdict=row.three_way)
    if len(seen) != len(joined):
        raise ValueError("Missing target series")


def retrospective(archives):
    """Rebuild all eligible July-June panels in one scan of the pinned sources."""
    roster = pd.concat([pd.read_csv(ROOT / name / "roster.csv").assign(source=name)
                        for name in ("known", "reserve")], ignore_index=True)
    hashes = {int(k): v["sha256"] for name in ("known", "repeat")
              for k, v in json.loads((ROOT / name / "sources.json").read_bytes()).items()}
    previous = None
    for year in range(2012, 2026):
        root = archives[0 if year >= 2022 else 1 if year >= 2018 else 2 if year >= 2013 else 3]
        current = read_monitor(root / f"daily_88101_{year}.zip", year, roster.aqs, hashes[year])
        if previous is not None:
            data = pd.concat([previous, current], ignore_index=True)
            for (_, anchor, site), group in roster.groupby(["source", "year", "site"]):
                offset = int(anchor) - year
                if 0 <= offset < len(PERIODS):
                    frame, _ = match(data, group, year, site)
                    if frame is not None:
                        yield PERIODS[offset], frame
        previous = current


def audit(archives, run):
    for name, origin, expected in (("pm25main", panel, 104), ("pm25reserve", reserve, 22)):
        frames = (f for _, group, _ in origin(*archives[:3]) for f in group)
        yield from estimate(run / name, frames, expected)
    by_period = {name: [] for name in PERIODS}
    for name, frame in retrospective(archives):
        by_period[name].append(frame)
    for name, count in zip(PERIODS, (78, 48, 37, 28, 23, 17, 10), strict=True):
        yield from estimate(run / name, by_period[name], count)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("run", type=Path)
    args.add_argument("out", type=Path)
    args.add_argument("--archives", type=Path, required=True, nargs=4)
    a = args.parse_args()
    result = pd.DataFrame(audit(a.archives, a.run))
    result.to_csv(a.out, mode="x", index=False, lineterminator="\n")
    print(pd.crosstab(result.outcome, result.impossible_to_beat_uniform))
