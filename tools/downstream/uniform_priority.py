"""Replay the pre-existing PM2.5 transfer stations and a SWAT+ forcing panel.

Use new writable output directories. Only public station codes, metrics and
input identifiers needed for a reproducible comparison are exported.
"""
import argparse
import csv
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil


def write(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", newline="", encoding="utf-8") as stream:
        table = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        table.writeheader()
        table.writerows(rows)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def network(work, dest):
    from pm25_network17 import one
    from pm25_targets17 import panel

    if os.getenv("ECODATA_PM25_STUDY_POLICY") != "stable" or os.getenv("ECODATA_DS_MAX_CALLS") != "0":
        raise ValueError("Expected stable offline policy")
    rows = []
    for year, site, frame in panel(work / "net"):
        case = work / "runs" / "869dfe5" / f"{year}-{site}" / "run.json"
        before, = (item for item in json.loads(case.read_bytes())
                   if item["stage"]["mode"] == "auto" and item["stage"]["arm"] == "combined")
        old = before["stage"]
        new, counts, _ = one(frame, year, site, "auto", "combined")
        for key in ("base_rmse", "idw_rmse", "uniform_rmse"):
            require(math.isclose(float(old[key]), float(new[key]), rel_tol=1.e-10, abs_tol=1.e-10),
                    f"Changed control {key} at {old['aqs']}")
        for key in ("aqs", "key", "first_test", "last_test"):
            require(new[key] == old[key], f"Changed support at {old['aqs']}")
        for version, stage, scores in (("old", old, before["counts"]), ("new", new, counts)):
            require(scores["days"] == 60, "Incomplete transfer window")
            rows.append(dict(version=version, year=year, site=site,
                             **{k: stage[k] for k in ("aqs", "first_test", "last_test", "key",
                                                       "route", "grouping_started", "verdict")},
                             **scores))
    require(len(rows) == 124 and len({r["aqs"] for r in rows}) == 62, "Missing transfer target")
    write(dest / "transfer.csv", rows)


def swat(work, dest):
    from swat_policy import compute
    import pandas as pd

    # First basin by code in the archived expansion. Match every zone, including
    # those without enough reference coverage. No discharge is used for routing.
    huc = "07060002"
    source = work / "swat" / huc
    fresh = dest / "work"
    target = fresh / "swat" / huc
    (target / "single").mkdir(parents=True)
    for path in sorted((source / "single").glob("*.pcp")):
        shutil.copyfile(path, target / "single" / path.name)
    shutil.copyfile(work / "expand.parquet", fresh / "expand.parquet")
    compute(fresh, huc, expansion=True)

    def decisions(folder):
        return json.loads((folder / "policy" / "decisions.json").read_bytes())

    def daily(folder, zone, decision):
        path = folder / "policy" / f"{zone}.csv"
        require(sha256(path.read_bytes()).hexdigest() == decision["sha256"], "Output changed")
        return pd.read_csv(path, index_col="date")

    previous, current = decisions(source), decisions(target)
    require(previous.keys() == current.keys() and len(current) == 34, "Zone mismatch")
    rows = []
    for zone, item in current.items():
        old = previous[zone]
        for key in ("source_sha256", "program", "gauge_sha256", "proxy_confirmation_days", "proxy_train_days"):
            require(old.get(key) == item.get(key), f"Changed {key}: {zone}")
        a, b = daily(source, zone, old), daily(target, zone, item)
        require(len(b) == 365 and b.index.is_unique and b[["single", "fixed"]].equals(a[["single", "fixed"]]),
                f"Changed time axis or control: {zone}")
        audit = json.loads((target / "policy" / zone / "audit.json").read_bytes())
        route = audit.get("uniform_routing", {})
        require(bool(route) or item["verdict"] == "UNSUPPORTED", f"Missing routing evidence: {zone}")
        require(bool(route.get("launch_groups")) == (route.get("reason") == "local_degradation"),
                f"Unprompted grouping: {zone}")
        rows.append(dict(zone=zone, route=route.get("reason", "unsupported"),
                         old_verdict=old["verdict"], new_verdict=item["verdict"],
                         old_accepted=old["accepted"], new_accepted=item["accepted"],
                         old_changed=old["changed"]["delivered"], new_changed=item["changed"]["delivered"],
                         days=len(b), delivery_differences=int((a.delivered != b.delivered).sum())))
    write(dest / "forcing.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["swat", "network"])
    parser.add_argument("work", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    (swat if args.mode == "swat" else network)(args.work, args.dest)
