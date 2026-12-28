"""Audit the completed prefix of WRF expansion. Preserve screening failures and unfinished work."""
from __future__ import annotations

import argparse
from pathlib import Path
import json
from datetime import datetime, timezone, timedelta

if __package__:
    from . import wrf_expand_batch as batch, wrf_expansion as plan, wrf_trial_report as report
else:
    import wrf_expand_batch as batch, wrf_expansion as plan, wrf_trial_report as report


def inventory(root):
    eligible = plan.eligible()
    rows = []
    pins = json.loads(plan.ORIGINS.read_text("utf8"))
    for rank, day in enumerate(plan.DAYS, 1):
        item = pins[day]
        status = item["status"]
        if day in eligible:
            start = datetime.strptime(day, "%Y%m%d").replace(tzinfo=timezone.utc)
            if (datetime.fromisoformat(item["server_last_modified"]) >= start
                    or datetime.fromisoformat(item["dates"]["time_coverage_start"]) != start-timedelta(days=16)
                    or plan.digest(root/"sst"/item["source"].split("/")[-1]) != item["sha256"]):
                raise ValueError("OISST pin or cutoff failed")
            d = root/day
            status = "RESERVE" if eligible.index(day) >= plan.TARGET else "SST_VERIFIED"
            if (d/"forcing").exists():
                status = "FORCING_STARTED"
            if (d/"forcing/gfs.t00z.pgrb2.0p25.f003.json").is_file():
                status = "FORCING_STAGED"
            for stage, path in (("BASELINE", "single"), ("CONTROLS", "review/model"), ("TRIAL", "trial/model")):
                if (d/path/"run.log").is_file():
                    lines = (d/path/"run.log").read_text(errors="replace").splitlines()
                    status = stage+"_GUEST_EXIT_0" if "GUEST_EXIT=0" in lines else stage+"_UNVERIFIED"
            if (d/"trial/metrics/trial.json").is_file():
                status = "COMPLETE"
        rows.append(dict(rank=rank, cycle=day, screen=item["status"], status=status,
                         counted=int(status=="COMPLETE"), server_last_modified=item.get("server_last_modified",""),
                         reason=item.get("reason","")))
    days = tuple(r["cycle"] for r in rows if r["counted"])
    if days != eligible[:len(days)] or len(days) > plan.TARGET:
        raise ValueError("nonconsecutive completed cases or exceeded target")
    return rows, days


def build(root, destination):
    rows, days = inventory(root)
    records = {}
    scores, pairs, water = [], [], []
    for day in days:
        info, weather, stations, buoys = batch.audit(root, day)
        records[day] = info
        scores.extend(weather)
        pairs.extend(stations)
        water.extend(buoys)
    destination.mkdir(parents=True, exist_ok=False)
    archive = report.archive
    archive.write_rows(destination/"expand_cases.csv", rows)
    if not days:
        return
    deltas, summary = report.differences(scores, days)
    for name, data in (("metrics", scores), ("pairs", pairs), ("sst_pairs", water),
                       ("deltas", deltas), ("summary", summary)):
        if data:
            archive.write_rows(destination/("expand_"+name+".csv"), data)
    report.trial.reviewed.save(destination/"expand_runs.json", records)
    report.plot(deltas, destination/"expand_rmse.svg", days)
    report.plot_fields(root, days[0], pairs, records[days[0]], destination/"expand_fields.svg")
    print(len(days), "new cycles with verified input, solver output and observations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("destination", type=Path)
    build(**vars(parser.parse_args()))
