"""Leakage-screened WRF SST persistence experiment using real archived inputs.

A historical field is held through +3 h. Never relabel it as a contemporaneous
observation or select an arm on verification observations.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

from netCDF4 import Dataset
import numpy as np

if __package__:
    from . import wrf_archive as archive, wrf_baseline as baseline, wrf_retro as retro, wrf_update as update
    from .wrf_cycle import CYCLES, HOLDOUT_DAY, cycle_label
    from .wrf_oisst import SOURCE, fetch as fetch_oisst
else:
    import wrf_archive as archive, wrf_baseline as baseline, wrf_retro as retro, wrf_update as update
    from wrf_cycle import CYCLES, HOLDOUT_DAY, cycle_label
    from wrf_oisst import SOURCE, fetch as fetch_oisst

EVIDENCE = Path(__file__).resolve().parents[2]/"docs/validation/downstream/wrf/oisst_asof_sources.json"
LAG_DAYS = 16
TIMES = ("time_coverage_start", "time_coverage_end", "date_created", "date_modified")


def check_times(metadata, start):
    """Check both the analysis interval and the vintage, always in UTC."""
    cutoff = start.replace(tzinfo=timezone.utc) if start.tzinfo is None else start.astimezone(timezone.utc)
    values = []
    for key in TIMES:
        stamp = metadata.get(key)
        if not isinstance(stamp, str):
            raise ValueError("missing OISST time evidence: " + key)
        dt = datetime.fromisoformat(stamp.strip().replace("Z", "+00:00"))
        if not dt.tzinfo:
            raise ValueError("UTC offset required: " + key)
        values.append(dt.astimezone(timezone.utc))
    first, last, made, modified = values
    if last >= cutoff or made >= cutoff or modified >= cutoff:
        raise ValueError("coverage, production or revision not strictly before initialization")
    if not first < last <= made <= modified:
        raise ValueError("inconsistent source chronology")
    if first != cutoff - timedelta(days=LAG_DAYS) or last != first + timedelta(days=1, seconds=-1):
        raise ValueError("not the preregistered historical UTC day")
    return {k: v.isoformat() for k, v in zip(TIMES, values)}


def check_archive(day, daily, sha, dates):
    """Pin official source bytes and origin timestamps even during offline replay."""
    key = (day + timedelta(days=LAG_DAYS)).strftime("%Y%m%d")
    record = json.loads(EVIDENCE.read_text(encoding="utf8"))[key]
    if (sha != record["sha256"] or daily.stat().st_size != record["bytes"]
            or record["source"] != SOURCE+day.strftime("%Y%m/")+daily.name):
        raise ValueError("unexpected NOAA source version")
    server = datetime.fromisoformat(record["server_last_modified"])
    cutoff = datetime.strptime(key, "%Y%m%d").replace(tzinfo=timezone.utc)
    if not server.tzinfo or not datetime.fromisoformat(dates["date_modified"]) <= server < cutoff:
        raise ValueError("origin timestamp outside preregistered bounds")
    return server.isoformat()


def fetch(directory):
    day = baseline.START - timedelta(days=LAG_DAYS)
    fetch_oisst(directory, day.strftime("%Y%m%d"))
    path = directory/f"oisst-avhrr-v02r01.{day:%Y%m%d}.nc"
    with Dataset(path) as ds:
        dates = check_times({k: getattr(ds, k, None) for k in TIMES}, baseline.START)
    check_archive(day, path, archive.sha(path), dates)


def targets(source, daily):
    from ecodata.algorithms.spatial_fusion_task import blend_fields

    when = baseline.START
    day = when - timedelta(days=LAG_DAYS)
    if daily.name != f"oisst-avhrr-v02r01.{day:%Y%m%d}.nc":
        raise ValueError("source date is not the preregistered day")
    sha = archive.sha(daily)
    with Dataset(daily) as ds:
        dates = check_times({k: getattr(ds, k, None) for k in TIMES}, when)
        if ds["ice"].dimensions != ds["sst"].dimensions:
            raise ValueError("ice and SST grids differ")
    check_archive(day, daily, sha, dates)
    data = baseline.files(source)
    _, _, init, _, _ = baseline.read_run(data)
    aux, ice = archive.lookup_day(daily, day, init)
    if archive.sha(daily) != sha:
        raise ValueError("SST source changed during preparation")
    base = init["SST"]
    valid = ((init["LANDMASK"] == 0) & (init["LAKEMASK"] == 0) & (init["SEAICE"] == 0)
             & np.isfinite(aux) & ~(ice > 0))
    if not valid.any():
        raise ValueError("no valid ocean support")
    held = np.where(valid, aux, base).astype("f4")
    fixed = blend_fields(base, held, .5).astype("f4")
    if not np.any(fixed != base):
        raise ValueError("historical source has no measurable effect")
    info = dict(protocol="asof_persistence_v1", cycle=when.isoformat()+"Z",
                end=baseline.END.isoformat()+"Z", lag_days=LAG_DAYS, **dates,
                source=SOURCE+day.strftime("%Y%m/")+daily.name, oisst_sha256=sha,
                initial_sha256=retro.digest(data["wrfinput_d01"]), valid_water=int(valid.sum()),
                arms={"single":"GFS", "fixed":"GFS and persisted OISST, 0.5 each",
                      "replacement":"persisted OISST on shared coverage"},
                evidence_role="held_out" if when.strftime("%Y%m%d") == HOLDOUT_DAY else "development",
                producer_cutoff_passed=True, publication_time_verified=False,
                upstream_independence_verified=False, forecast_skill_established=False,
                used_station_values_for_selection=False, reviewed_fusion=False)
    return data["wrfinput_d01"], {"fixed": fixed, "replacement": held}, info


def prepare(source, daily, output):
    original, fields, receipt = targets(source, daily)
    prepared = output/"prepared"
    prepared.mkdir(parents=True)
    for arm, target in fields.items():
        path = prepared/arm/"wrfinput_d01"
        path.parent.mkdir()
        path.write_bytes(original)
        with Dataset(path, "r+") as ds:
            ds["SST"][0] = target
        _, saved, _, stats = retro.audit_update(original, path.read_bytes())
        if not np.array_equal(saved, target):
            raise ValueError("SST writeback mismatch")
        receipt[arm] = dict(stats, sha256=archive.sha(path))
    (prepared/"writeback.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf8")
    update.seed(source, prepared, output/"updated")


def verify(source, daily, output, weather):
    original, fields, info = targets(source, daily)
    prepared = output/"prepared"
    receipt = json.loads((prepared/"writeback.json").read_text(encoding="utf8"))
    if any(receipt.get(k) != v for k, v in info.items()):
        raise ValueError("frozen SST source or protocol changed")
    for arm, target in fields.items():
        raw = (prepared/arm/"wrfinput_d01").read_bytes()
        _, saved, _, _ = retro.audit_update(original, raw)
        if not np.array_equal(saved, target):
            raise ValueError("changed frozen arm")
    metrics = output/"metrics"
    update.verify(source, prepared, output/"model/run.tar", weather, metrics)
    checked = json.loads((metrics/"update.json").read_text(encoding="utf8"))
    issues = []
    for arm in fields:
        delta = checked["cases"][arm]["vs_single"]["end"]
        for key in ("SST", "T2", "U10", "V10"):
            if not delta[key]["nonzero"]:
                issues.append(arm + ": no response in " + key)
    server = check_archive(baseline.START - timedelta(days=LAG_DAYS), daily, info["oisst_sha256"], info)
    report = dict(info, server_last_modified=server, response_passed=not issues, issues=issues,
                  retained_cycle_sha256=archive.sha(metrics/"update.json"),
                  paired_scores_sha256=archive.sha(metrics/"update_metrics.csv"))
    (metrics/"asof.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
    if issues:
        raise ValueError("physical response absent, see asof.json")


def report(root, output):
    """Include every registered cycle, all arms and all QC strata, even empty ones."""
    rows = []
    sources = json.loads(EVIDENCE.read_text(encoding="utf8"))
    for day in CYCLES:
        folder = root/day/"metrics"
        info = json.loads((folder/"asof.json").read_text(encoding="utf8"))
        start = datetime.strptime(day, "%Y%m%d")
        if (info["cycle"] != start.isoformat()+"Z" or info["protocol"] != "asof_persistence_v1"
                or info["evidence_role"] != ("held_out" if day == HOLDOUT_DAY else "development")
                or info["issues"] or not info["response_passed"] or not info["producer_cutoff_passed"]
                or info["used_station_values_for_selection"] or info["reviewed_fusion"]
                or info["oisst_sha256"] != sources[day]["sha256"]):
            raise ValueError(day + ": unverifiable run")
        check_times(info, start)
        if (info["retained_cycle_sha256"] != archive.sha(folder/"update.json")
                or info["paired_scores_sha256"] != archive.sha(folder/"update_metrics.csv")):
            raise ValueError(day + ": changed scores or physical evidence")
        cases = json.loads((folder/"update.json").read_text(encoding="utf8"))["cases"]
        with (folder/"update_metrics.csv").open(encoding="utf8", newline="") as stream:
            scores = list(csv.DictReader(stream))
        label = cycle_label(day)
        required = {(label+"_update_"+arm, qc) for arm in update.ARMS
                    for qc in ("blank", "passed", "additional_good")}
        if len(scores) != len(required) or {(r["case"], r["qc"]) for r in scores} != required:
            raise ValueError(day + ": missing arm or quality group")
        for score in scores:
            arm = score["case"].rsplit("_", 1)[1]
            delta = cases[arm]["vs_single"]["end"]
            rows.append(dict(cycle_utc=info["cycle"], role=info["evidence_role"],
                             oisst_day=info["time_coverage_start"][:10], arm=arm,
                             **{k+"_cells": delta[k]["nonzero"] for k in ("SST", "T2", "U10", "V10")},
                             **score))
    if output.exists():
        raise FileExistsError(output)
    archive.write_rows(output, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("prepare", "verify"):
        cmd = sub.add_parser(name)
        for field in ("source", "daily", "output"):
            cmd.add_argument(field, type=Path)
        if name == "verify":
            cmd.add_argument("weather", type=Path)
    sub.add_parser("fetch").add_argument("directory", type=Path)
    cmd = sub.add_parser("report")
    cmd.add_argument("root", type=Path)
    cmd.add_argument("output", type=Path)
    args = vars(parser.parse_args())
    action = args.pop("action")
    {"fetch": fetch, "prepare": prepare, "verify": verify, "report": report}[action](**args)
