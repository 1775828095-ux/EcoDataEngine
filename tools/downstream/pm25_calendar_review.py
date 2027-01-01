"""Pair fixed PM2.5 calendar cohorts across two source snapshots, offline."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pm25_calendar import PLANS, aggregate, digest, load_frame, roster, selected

VERSIONS = ("before", "after")
CONTROLS = ("days", "windows", "background_sse", "background_sae", "idw_sse", "idw_sae", "high_days")


def require(value, message):
    if not value:
        raise ValueError(message)


def load_run(root, record, version, inventory, codes):
    row = json.loads((root / version / f"{record.year}-{record.aqs}.json").read_bytes())
    code = row["code"]
    require(code["inventory"] == inventory and code["sample"] == record.fingerprint,
            "Inventory or input changed")
    require(code["platform"] == codes.setdefault(version, code["platform"]), "Mixed source snapshots")
    items = row["rows"]
    require([(e["mode"], e["arm"]) for e in items] == PLANS, "Missing or reordered plans")
    return items


def matched(before, after):
    controls = None
    for left, right in zip(before, after, strict=True):
        for arm in (left, right):
            m = arm["stats"]
            same = (arm["key"], *(m[k] for k in CONTROLS))
            require(same[0] and same[1:3] == (60, 1), "Unexpected control window")
            if controls is None:
                controls = same
            require(controls == same, "Unpaired control or confirmation sample")
        yield left, right


def disjoint_triples(records, sites):
    """Take one full year per target without sharing target or donor IDs.

    Prefer a forward year. For ties take the nearest available year and
    then the lowest AQS identifier. Do not read a single prediction.
    """
    ranked = records.assign(past=records.period.eq("earlier"),
                            distance=(records.year - records.anchor).abs())
    used, keep = set(), set()
    for rec in ranked.sort_values(["past", "distance", "aqs"]).itertuples():
        rows = sites[(sites.source == rec.source) & (sites.year == rec.anchor) & (sites.site == rec.site)]
        ids = set(rows.aqs)
        require(len(ids) == 3 and int(rec.aqs) in ids, "Expected one original triple")
        if ids.isdisjoint(used):
            keep.add((rec.year, rec.aqs))
            used.update(ids)
    return keep


def collect(work):
    sites = roster()
    codes, seen, measures, primary, inventory = {}, set(), [], [], []
    unique = disjoint_triples(selected(work / "calendar"), sites)
    for name, quarter in (("calendar", 4), ("q3", 1), ("q6", 2), ("q9", 3)):
        root = work / name
        source = digest(root / "calendar.csv")
        for rec in selected(root).itertuples():
            frame = load_frame(root, rec, sites)
            dates = frame.grid_time.iloc[-60:]
            require(str(dates.iloc[0].date()) == rec.test and str(dates.iloc[-1].date()) == rec.last,
                    "Mismatched test window")
            quarterly = dates.dt.quarter.eq(quarter).all()
            require(quarterly or quarter == 4, "Wrong seasonal cohort")
            if quarterly:
                keys = {(rec.aqs, date) for date in dates}
                require(len(keys) == 60 and not (keys & seen), "Overlapping target test days")
                seen.update(keys)
            kinds = []
            if quarter == 4:
                kinds.append("calendar")
                if (rec.year, rec.aqs) in unique:
                    kinds.append("disjoint_triples")
            if quarterly:
                kinds += [f"Q{quarter}", "quarters", rec.period, "quarters/" + rec.source]
            runs = [load_run(root, rec, tag, source, codes) for tag in VERSIONS]
            entry = dict(window=name, aqs=rec.aqs, year=rec.year, period=rec.period,
                         panel=rec.source, complete_quarter=bool(quarterly),
                         disjoint="disjoint_triples" in kinds, test=rec.test, last=rec.last)
            inventory.append(dict(entry, sample=rec.fingerprint, key=runs[0][0]["key"]))
            for index, (left, right) in enumerate(matched(*runs)):
                if not index:
                    changed = left["delivered"] != right["delivered"]
                    primary.append(dict(entry, changed=changed,
                                        old_verdict=left["verdict"], new_verdict=right["verdict"],
                                        old_product=left["stats"]["products"], new_product=right["stats"]["products"],
                                        **{"delta_" + k: right["stats"][k] - left["stats"][k] for k in (
                                            "candidate_sse", "delivery_sse", "delivery_improved",
                                            "delivery_high_worse", "delivery_ordinary_worse",
                                            "delivery_high_severe", "delivery_ordinary_severe")}))
                for version, row in zip(VERSIONS, (left, right), strict=True):
                    stats = Counter(row["stats"])
                    stats["triggered"] = int(bool(row["trigger"]))
                    for label in kinds:
                        measures.append((rec.year, version, rec.aqs, index, stats, label))
    require(len(set(codes.values())) == 2, "Identical source snapshots")
    return measures, pd.DataFrame(inventory), pd.DataFrame(primary), codes


def summarize(measures):
    for scope in sorted({m[5] for m in measures}):
        for index, (mode, arm) in enumerate(PLANS):
            group = [m for m in measures if m[5] == scope and m[3] == index]
            if not group:
                continue
            for version in VERSIONS:
                result = aggregate(group, scope, version)
                result["years"] = result.pop("panels")
                yield dict(mode=mode, arm=arm, **result)


def sensitivity(paired):
    """Drop one target with all its windows. Not a confidence interval."""
    for scope, frame in (("calendar", paired[paired.window == "calendar"]),
                         ("quarters", paired[paired.complete_quarter])):
        units = frame.groupby("aqs").delta_delivery_sse.sum()
        if len(units) < 2:
            continue
        remaining = units.sum() - units
        yield dict(scope=scope, windows=len(frame), changed=int(frame.changed.sum()),
                   improved=int((units < 0).sum()), tied=int((units == 0).sum()),
                   worsened=int((units > 0).sum()), delta_sse=units.sum(),
                   min_without_one=remaining.min(), max_without_one=remaining.max())


def main(work, output):
    measures, inventory, paired, codes = collect(work)
    summary = pd.DataFrame(summarize(measures))
    output.mkdir(parents=True, exist_ok=False)
    for name, data in (("summary", summary), ("changes", paired[paired.changed | paired.delta_candidate_sse.ne(0)]),
                       ("samples", inventory), ("sensitivity", pd.DataFrame(sensitivity(paired)))):
        data.to_csv(output / f"{name}.csv", index=False, lineterminator="\n")
    (output / "code.json").write_text(json.dumps(codes, indent=2) + "\n", encoding="utf-8")
    print(summary[(summary["mode"] == "auto") & (summary.arm == "combined")][[
        "scope", "version", "windows", "stations", "triggered", "products", "dynamic_products",
        "delivery_rmse", "delivery_improved", "delivery_high_worse", "delivery_ordinary_worse"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.work, args.output)
