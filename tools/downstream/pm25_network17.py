"""Compare immutable PM2.5 implementations on new targets. Only outputs after confirmation are scored."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from check_pm25_transfer import PLANS
from pm25_replay8 import (catalogue_trace, diagnostic, evaluate_arm, group_trace, local_trace,
                          paired_regimes, verify_seal)
from pm25_targets17 import DEST, REVISIONS, digest, panel, unchanged
from pm25_temporal_audit import aggregate, measure


def records(table):
    return [{k: str(v) for k, v in row.items()} for row in table.to_dict("records")]


def one(frame, year, site, mode, arm, *, site_table=None):
    reports, daily, receipts = [], [], []
    station = frame.attrs["sites"][0][0]

    def capture(bounded, report, product, station_info, folder, *, raw_predictors):
        if report["three_way_confirmation"]["equal_sample_count"] != 60:
            raise ValueError("Unexpected review support")
        reports.append(report)
        _, receipt = local_trace(bounded, report, product, station_info, folder,
                                 raw_predictors=raw_predictors)
        if receipt:
            receipts.append(receipt)

    def post(held, values, assignments, tree, delivered):
        block = diagnostic(frame, year, site, held, values, assignments)
        block["delivered"] = block.candidate if delivered else block.background
        daily.append(block.assign(product=delivered))

    _, (r,) = evaluate_arm([frame], mode, arm, trace=post, site_table=site_table, replay_trace=capture)
    (report,), (data,) = reports, daily
    if mode == "auto" and arm == "combined":
        verify_seal(frame, report, site_table=site_table)
    if len(receipts) != int(r["product"]) + int(r["trial"]):
        raise ValueError("Unaccounted artifact")
    stage = group_trace(year, site, station, report)
    review = report["three_way_confirmation"]
    info = dict(stage, mode=mode, arm=arm, product=r["product"], trial=r["trial"], pilot=r["pilot"],
                classifier=report["initial_partition"]["origin"], key=report["confirmation_fingerprint"],
                base_rmse=r["base"]["rmse"], idw_rmse=r["idw"]["rmse"],
                uniform_rmse=r["uniform"]["rmse"] if r["uniform"] is not None else None,
                candidate_rmse=r["candidate"]["rmse"], default_rule_rmse=r["default_rule"]["rmse"],
                checked_rows=sum(t["checked_rows"] for t in receipts),
                idw_changed=receipts[0]["idw_impact"] if r["product"] else 0,
                boundary_excessive=review["boundary_audit"]["excessive"],
                review_uniform=review["global_best"]["RMSE"], review_dynamic=review["dynamic_regime"]["RMSE"],
                audit=r["audit_reason"], last_fit=str(frame.grid_time.iloc[59].date()),
                confirm=str(frame.grid_time.iloc[-120].date()), first_test=str(frame.grid_time.iloc[-60].date()),
                last_test=str(frame.grid_time.iloc[-1].date()))
    if mode == "auto" and arm == "combined":
        info["graph_audit"] = catalogue_trace(report)
    stats = measure(stage["aqs"], {k: str(v) for k, v in info.items()}, records(data))
    for name, key in (("candidate", "candidate"), ("delivery", "default_rule")):
        if (stats[name+"_high_severe"] + stats[name+"_ordinary_severe"] != r[key]["severe"]
                or stats[name+"_changed_days"] != r[key]["changed"]):
            raise ValueError("Scoring drift")
    return info, stats, data


def run(work, snapshot, version):
    if os.getenv("ECODATA_PM25_STUDY_POLICY") != "stable" or os.getenv("ECODATA_DS_MAX_CALLS") != "0":
        raise ValueError("Offline default policy required")
    source = snapshot / "src"
    if (not Path(paired_regimes.__file__).resolve().is_relative_to(source.resolve())
            or snapshot.name != version[:7]):
        raise ValueError("Incorrect platform snapshot on PYTHONPATH")
    target = work / "runs" / snapshot.name
    target.mkdir(exist_ok=False, parents=True)
    modules = {str(path.relative_to(source).as_posix()): digest(path) for path in sorted(source.rglob("*.py"))}
    manifest = dict(revision=version, plan=digest(DEST / "plan.md"), frozen=digest(DEST / "manifest.json"),
                    implementation=digest(Path(__file__)), modules=modules)
    (target / "source.json").write_bytes(json.dumps(manifest, indent=2).encode())
    for year, site, frame in panel(work / "net"):
        folder = target / f"{year}-{site}"
        folder.mkdir()
        items, days = [], []
        for mode, arm in PLANS:
            info, counts, data = one(frame, year, site, mode, arm)
            items.append(dict(stage=info, counts=counts))
            days.append(data.assign(mode=mode, arm=arm))
        (folder / "daily.csv").write_bytes(pd.concat(days).to_csv(index=False, lineterminator="\n").encode())
        (folder / "run.json").write_bytes(json.dumps(items, allow_nan=False, default=lambda x:x.item()).encode())
        print(snapshot.name, year, site, len(items), flush=True)


def summarize(work):
    entries, detail = [], []
    frozen = json.loads((DEST / "manifest.json").read_bytes())
    for revision in REVISIONS:
        folder = work / "runs" / revision[:7]
        spec = json.loads((folder / "source.json").read_bytes())
        if (spec["revision"] != revision or spec["frozen"] != digest(DEST / "manifest.json")
                or spec["implementation"] != digest(Path(__file__))):
            raise ValueError("Mixed protocols")
    for year, site, frame in panel(work / "net"):
        common, key = None, None
        held = frame.iloc[-60:]
        for revision in REVISIONS:
            version = revision[:7]
            folder = work / 'runs' / version / f"{year}-{site}"
            data = pd.read_csv(folder / "daily.csv", dtype={"aqs":str}, float_precision="round_trip")
            results = json.loads((folder / "run.json").read_bytes())
            if len(data) != len(PLANS)*60:
                raise ValueError("Incomplete test")
            for (mode, arm), item in zip(PLANS, results, strict=True):
                stage, counts = item["stage"], item["counts"]
                if mode != stage["mode"] or arm != stage["arm"] or stage["aqs"] != f"{frame.attrs['sites'][0][0]:09d}":
                    raise ValueError("Unmatched plan or site")
                part = data[(data["mode"] == mode) & (data.arm == arm)].reset_index(drop=True)
                controls = part[["aqs","day","observed","background","idw","train_p90","high","allowance"]]
                if common is None:
                    common, key = controls, stage["key"]
                    np.testing.assert_array_equal(common.day, held.grid_time.dt.strftime("%Y-%m-%d"))
                    for column in ("observed","background","idw"):
                        np.testing.assert_array_equal(common[column], held[column])
                if key != stage["key"] or not key or not controls.equals(common):
                    raise ValueError("Mismatch between runs")
                if measure(stage["aqs"], {k:str(v) for k,v in stage.items()}, records(part)) != counts:
                    raise ValueError("Incorrect day counts")
                label = (mode, arm)
                entries.append((year, version, stage["aqs"], label, Counter(counts)))
                row = {k:stage[k] for k in (
                    "year","site","aqs","mode","arm","pilot","classifier","grouping_started","risk_axis",
                    "feature","groups","three_way","verdict","audit","product","trial","checked_rows",
                    "idw_changed","boundary_excessive","review_uniform","review_dynamic","uniform_rmse","key")}
                row.update(aggregate(entries[-1:], "target", version))
                detail.append(row)
    if len(entries) != frozen["targets"]*len(REVISIONS)*len(PLANS):
        raise ValueError("Incomplete arms")
    summary = []
    for version in (r[:7] for r in REVISIONS):
        for label in PLANS:
            subset = [e for e in entries if e[3] == label]
            record = aggregate(subset, "/".join(label), version)
            record["years"] = record.pop("panels")
            summary.append(record)
    for filename, rows in [("summary.csv",summary), ("stations.csv",detail)]:
        unchanged(DEST / filename, pd.DataFrame(rows).to_csv(index=False, lineterminator="\n").encode())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("--snapshot", type=Path)
    args = cli.parse_args()
    if args.snapshot:
        (revision,) = [r for r in REVISIONS if r.startswith(args.snapshot.name)]
        run(args.work, args.snapshot, revision)
    else:
        summarize(args.work)
