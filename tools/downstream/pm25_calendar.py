"""Fixed-station, disjoint calendar tests for PM2.5 transfer. Keep raw observations local."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from check_pm25_transfer import PLANS
from pm25_midyear8 import ROOT, match_period, read_monitor
from pm25_temporal_audit import aggregate
from pm25_unused7 import digest

PANELS = ("pm8/known", "pm8/reserve", "pm17")


def roster():
    all_sites = pd.concat([pd.read_csv(ROOT.parent / panel / "roster.csv").assign(source=panel)
                           for panel in PANELS], ignore_index=True)
    targets = all_sites[all_sites.role == "target"]
    if len(targets) != 188 or not targets.aqs.is_unique:
        raise ValueError("Changed station panels")
    return all_sites


def period(source, anchor, year):
    """Whole calendar years outside the earlier target's review and test series."""
    # Original calendar plus July-June windows ending in years anchor to anchor-6.
    # The transfer panel has just the July-June window for anchor.
    if year > anchor:
        return "later"
    if year < anchor - (1 if source == "pm17" else 7):
        return "earlier"
    return "excluded"


def fingerprint(frame):
    return hashlib.sha256(frame.to_csv(index=False, lineterminator="\n").encode()).hexdigest()


def bounds(year, month):
    if month not in (3, 6, 9, 12):
        raise ValueError("Use an end of quarter")
    end = pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd()
    start = end + pd.Timedelta(days=1) - pd.DateOffset(years=1)
    return start, end


def prepare(archives, work, month=12):
    roots = {int(k): v["sha256"] for panel in ("known", "repeat")
             for k, v in json.loads((ROOT / panel / "sources.json").read_bytes()).items()}
    sites = roster()
    records = []
    data_dir = work / "input"
    data_dir.mkdir(parents=True, exist_ok=False)
    previous = None
    for year in range(2008, 2026):
        archive = archives[0 if year >= 2022 else 1 if year >= 2018 else 2 if year >= 2013 else 3]
        current = read_monitor(archive / f"daily_88101_{year}.zip", year, sites.aqs, roots[year])
        start, end = bounds(year, month)
        data = pd.concat([previous, current], ignore_index=True) if previous is not None and month != 12 else current
        data = data.loc[data.date.between(start, end)]
        previous = current
        index = {k: g for k, g in data.groupby("aqs")}
        for (source, anchor, site), group in sites.groupby(["source", "year", "site"]):
            target = int(group.loc[group.role == "target", "aqs"].item())
            kind = period(source, anchor, year)
            row = dict(year=year, anchor=anchor, source=source, site=site, aqs=f"{target:09d}",
                       period=kind, status="overlap")
            records.append(row)
            if kind == "excluded":
                continue
            if start.year < 2008 or period(source, anchor, start.year) != kind:
                row["status"] = "incomplete_or_overlap"
                continue
            if not set(group.aqs).issubset(index):
                row["status"] = "missing_monitor"
                continue
            part = pd.concat([index[k] for k in group.aqs], ignore_index=True)
            frame, reason = match_period(part, group, start, end, site)
            row["status"] = reason if frame is None else "eligible"
            if frame is None:
                continue
            if month != 12:
                row["end_month"] = month
                if frame.grid_time.iloc[-60] < end.to_period("Q").start_time:
                    row["status"] = "outside_quarter"
                    continue
            row.update(poc=reason, paired=len(frame), fingerprint=fingerprint(frame),
                       first=str(frame.grid_time.iloc[0].date()), test=str(frame.grid_time.iloc[-60].date()),
                       last=str(frame.grid_time.iloc[-1].date()))
            frame.to_csv(data_dir / f"{year}-{target}.csv", index=False, lineterminator="\n")
        print(year, sum(r["status"] == "eligible" for r in records), flush=True)
    pd.DataFrame(records).to_csv(work / "calendar.csv", index=False, lineterminator="\n")


def selected(work):
    full = pd.read_csv(work / "calendar.csv", dtype={"aqs": str})
    if len(full) != 188 * 18 or full.duplicated(["year", "aqs"]).any():
        raise ValueError("Incomplete inventory")
    return full[full.status == "eligible"].reset_index(drop=True)


def load_frame(work, record, sites):
    frame = pd.read_csv(work / "input" / f"{record.year}-{int(record.aqs)}.csv",
                        float_precision="round_trip", parse_dates=["grid_time"], dtype={"station": str})
    subset = sites[(sites.source == record.source) & (sites.year == record.anchor) & (sites.site == record.site)]
    group = subset.set_index("role").loc[["target", "first", "second"]]
    start, end = bounds(record.year, int(getattr(record, "end_month", 12)))
    if (fingerprint(frame) != record.fingerprint or int(group.aqs.iloc[0]) != int(record.aqs)
            or not frame.grid_time.between(start, end).all() or not frame.grid_time.is_unique
            or not frame.grid_time.is_monotonic_increasing
            or period(record.source, record.anchor, start.year) != record.period
            or period(record.source, record.anchor, record.year) != record.period or record.period == "excluded"):
        raise ValueError("Invalid station frame")
    frame.attrs.update(pollutant="PM25", sites=[(int(r.aqs), (r.latitude, r.longitude)) for r in group.itertuples()])
    return frame


def run(work, source, tag, shard, shards):
    from pm25_network17 import one, paired_regimes
    if not Path(paired_regimes.__file__).resolve().is_relative_to(source.resolve()):
        raise ValueError("Check platform PYTHONPATH")
    if os.getenv("ECODATA_PM25_STUDY_POLICY") != "stable" or os.getenv("ECODATA_DS_MAX_CALLS") != "0":
        raise ValueError("Offline stable protocol required")
    target = work / tag
    target.mkdir(exist_ok=True, parents=True)
    files = {path.relative_to(source).as_posix(): digest(path) for path in sorted(source.rglob("*.py"))}
    seal = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    inventory = digest(work / "calendar.csv")
    sites = roster()
    for rec in selected(work).iloc[shard::shards].itertuples():
        frame = load_frame(work, rec, sites)
        path = target / f"{rec.year}-{rec.aqs}.json"
        code = dict(platform=seal, inventory=inventory, sample=rec.fingerprint)
        if path.exists():
            if json.loads(path.read_bytes())["code"] != code:
                raise ValueError("Mismatched resume")
            continue
        rows = []
        for mode, arm in PLANS:
            info, stats, daily = one(frame, rec.year, rec.site, mode, arm)
            if rows and info["key"] != rows[0]["key"]:
                raise ValueError("Different review panel")
            for name in ("observed", "background", "idw"):
                np.testing.assert_array_equal(daily[name], frame[name].iloc[-60:])
            rows.append(dict(mode=mode, arm=arm, key=info["key"], trigger=info["grouping_started"],
                             verdict=info["verdict"], stats=dict(stats),
                             delivered=hashlib.sha256(np.asarray(daily.delivered, "<f8").tobytes()).hexdigest()))
        encoded = json.dumps(dict(code=code, rows=rows), allow_nan=False, default=lambda x: x.item())
        temp = path.with_suffix(".tmp")
        temp.write_bytes(encoded.encode())
        temp.replace(path)
        print(rec.Index, rec.year, rec.aqs, len(rows), flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--archives", type=Path, nargs=4)
    parser.add_argument("--month", type=int, choices=(3, 6, 9, 12), default=12)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--tag", choices=("before", "after"))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if args.archives:
        prepare(args.archives, args.work, args.month)
    elif args.tag and args.source and 0 <= args.shard < args.shards:
        run(args.work, args.source, args.tag, args.shard, args.shards)
    else:
        parser.error("Supply --archives or --source and --tag")
