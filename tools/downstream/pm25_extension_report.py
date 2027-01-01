"""Summarise paired PM2.5 replays. Reject changes in eligibility, time order or controls."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

if __package__:
    from . import pm25_audit as audit
else:
    import pm25_audit as audit

FOLDER = audit.HERE.parent / "pm4"
ARMS = {("auto", s) for s in ("combined", "balanced", "random", "replacement", "rollback", "neither")}
ARMS.add(("tree", "combined"))
COUNTS = {2024: 16, 2025: 16, 2023: 16, 2022: 16, 2021: 16, 2020: 9, 2019: 4, 2018: 2}


def check_roster(roster, panel):
    if (not roster.aqs.str.fullmatch(r"\d{9}").all() or roster.aqs.duplicated().any()
            or roster.isna().any().any() or roster.duplicated(["latitude", "longitude"]).any()
            or not roster.latitude.between(-90, 90).all() or not roster.longitude.between(-180, 180).all()):
        raise ValueError("Invalid or reused AQS identity")
    period = [pd.to_datetime(roster[c], errors="raise")
              for c in ("last_fit", "first_confirmation", "first_evaluation")]
    if (roster.paired_days.lt(180).any() or (period[0] >= period[1]).any()
            or ((period[2] - period[1]).dt.days < 60).any()
            or any(not d.dt.year.eq(roster.year).all() for d in period)):
        raise ValueError("Time leakage")
    if set(roster.year) != set(COUNTS) or set(panel) != set(map(str, COUNTS)):
        raise ValueError("Missing AQS year")
    excluded = 189
    for year, count in COUNTS.items():
        group = roster[roster.year == year]
        roles = group.groupby("site").role.apply(sorted)
        meta = panel[str(year)]
        if (set(roles.index) != set(range(1, count + 1))
                or any(r != ["first", "second", "target"] for r in roles)
                or group.groupby("site").paired_days.nunique().max() != 1
                or group.paired_days.sum() != 3 * meta["paired_days"]
                or meta["targets"] != count or meta["donors"] != 2 * count or meta["excluded"] != excluded):
            raise ValueError("Unmatched target/auxiliary records")
        excluded += len(group)


def compare(old, new):
    keys = {(y, m, a, s) for y, n in COUNTS.items() for m, a in ARMS for s in range(1, n+1)}
    if set(old.index) != keys or not old.index.equals(new.index):
        raise ValueError("Incomplete or unpaired runs")
    previous = audit.load(audit.HERE / "post-root.csv")
    pd.testing.assert_frame_equal(previous, old.loc[previous.index, previous.columns], check_exact=True)
    cols = [c for c in old if c.startswith(("idw_", "base_", "uniform_"))] + ["pilot", "fit_rows"]
    pd.testing.assert_frame_equal(old[cols], new[cols], check_exact=True)
    inactive = old.index.get_level_values("arm").isin(["neither", "rollback"])
    pd.testing.assert_frame_equal(old[inactive], new[inactive], check_exact=True)
    if (new.accepted_bounds > new.bounded_groups).any() or (new.accepted_bounds < 0).any():
        raise ValueError("Inconsistent local optimizer counts")
    summaries = []
    for tag, cases in (("reference", old), ("experiment", new)):
        for (y, mode, arm), frame in cases.groupby(level=["year", "mode", "arm"]):
            stats = dict(version=tag, year=y, mode=mode, arm=arm, stations=len(frame),
                         days=frame.base_n.sum(), released=frame["product"].sum(),
                         bounded=frame.bounded_groups.sum(), selected=frame.accepted_bounds.sum())
            for key in ("base", "idw", "candidate", "uniform", "default_rule"):
                stats[key + "_rmse"] = np.sqrt(frame[key + "_rmse"].pow(2).mean())
                stats[key + "_severe"] = frame[key + "_severe"].sum()
            for ref in ("base", "idw"):
                delta = frame.default_rule_rmse - frame[ref + "_rmse"]
                stats[ref + "_better_than_ref"] = delta.lt(-1e-10).sum()
                stats[ref + "_worse_than_ref"] = delta.gt(1e-10).sum()
            summaries.append(stats)
    return pd.DataFrame(summaries)


def digest(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def assemble(old, new, folder):
    if (old / "roster.csv").read_bytes() != (new / "roster.csv").read_bytes():
        raise ValueError("Different station panels")
    a, b = [json.loads((d / "report.json").read_bytes()) for d in (old, new)]
    if (a["panel"] != b["panel"] or a["protocol"] != b["protocol"]
            or a.get("bounded", False) or not b["bounded"] or a["optimizer"] == b["optimizer"]):
        raise ValueError("Different input, policy or solver identities")
    if a["protocol"] != digest(folder / "plan.md"):
        raise ValueError("Protocol has changed")
    check_roster(pd.read_csv(new / "roster.csv", dtype={"aqs": str}), b["panel"])
    summary = compare(audit.load(old / "sites.csv"), audit.load(new / "sites.csv"))
    shutil.copyfile(new / "roster.csv", folder / "roster.csv")
    shutil.copyfile(old / "sites.csv", folder / "reference.csv")
    shutil.copyfile(new / "sites.csv", folder / "experiment.csv")
    summary.to_csv(folder / "summary.csv", index=False, lineterminator="\n")
    receipt = dict(reference=a["optimizer"], experiment=b["optimizer"], protocol=a["protocol"],
                   source="https://aqs.epa.gov/aqsweb/airdata/daily_88101_YEAR.zip", panel=b["panel"])
    (folder / "sources.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf8")


def verify(folder):
    info = json.loads((folder / "sources.json").read_bytes())
    if digest(folder / "plan.md") != info["protocol"]:
        raise ValueError("Protocol has changed")
    check_roster(pd.read_csv(folder / "roster.csv", dtype={"aqs": str}), info["panel"])
    recalculated = compare(audit.load(folder / "reference.csv"), audit.load(folder / "experiment.csv"))
    pd.testing.assert_frame_equal(recalculated, pd.read_csv(folder / "summary.csv"), atol=1e-12, rtol=1e-12)
    return recalculated


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assemble", nargs=2, type=Path, metavar=("REFERENCE", "EXPERIMENT"))
    opts = p.parse_args()
    if opts.assemble:
        assemble(*opts.assemble, FOLDER)
    print(verify(FOLDER).groupby("version")[["stations", "days", "released"]].sum())
