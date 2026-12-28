"""Frozen 01 UTC restart, 02–13 UTC ozone diagnostics. Same event, no refit."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

if __package__:
    from . import camx_restart_score as base
else:
    import camx_restart_score as base

native, study, aqs = base.native, base.study, base.aqs
HOURS = tuple(range(2, 13))
ARMS = native.ARMS


def validated_fields(root, work, prior):
    plan = native.PLAN.parents[1] / "followup/camx_window.md"
    if hashlib.sha256(plan.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != native.WINDOW_SHA:
        raise ValueError("Window protocol changed")
    frozen = base.locked_review(work)
    old, sites, evidence = base.validate(root, prior)
    run, receipt = native.source(root)
    expected = json.loads((run / "predefined/scope.json").read_bytes())["grid"]
    if len(sites) != 237 or not sites.site.is_unique or frozen["arms"]["default"]["solve_as"] != "original":
        raise ValueError("Unexpected cohort or fallback")
    fields, checks = {}, {}
    for name in ARMS:
        key = frozen["arms"][name]["solve_as"]
        if key in fields:
            fields[name] = fields[key]
            continue
        folder = work / key
        data, grid, check = base.verify_arm(folder, key, frozen, sites, receipt, extended=True)
        control, files = native.build_control(root, folder / native.DAY, folder / "input.inst")
        if (control.replace("2016,06,10,0200,", "2016,06,10,1300,") !=
                (folder / native.DAY / "CAMx.in").read_text(encoding="ascii")
                or files != json.loads((folder / "run.json").read_bytes())["inputs"]):
            raise ValueError("Changed forcing or control")
        if grid != expected or not np.array_equal(data[0], old[key]):
            raise ValueError(f"Grid or first hour differs for {key}")
        check["first_hour_reference"] = evidence["runs"][key]["receipt_sha256"]
        check["first_hour_identical"] = True
        check["input_inst_sha256"] = frozen["arms"][name]["sha256"]
        check["response"] = [base.contrast(x, y) for x, y in zip(data[1:], fields.get("original", data[1:]))]
        fields[name], checks[name] = data[1:], check
    if len(checks) != 4 or len({c["control_sha256"] for c in checks.values()}) != 1:
        raise ValueError("Unmatched control files")
    return fields, sites, checks


def eligible(frame, sites):
    """Require exactly one valid record at the frozen coordinates in every new hour."""
    frames = []
    for hour in HOURS:
        cleaned = aqs.clean(frame, aqs.START + hour * aqs.HOUR)
        frames.append(sites.merge(cleaned, on=["site", "latitude", "longitude", "datum"],
                                  validate="1:1").assign(hour_utc=hour))
    matches = pd.concat(frames, ignore_index=True)
    counts = matches.groupby("site").size()
    coverage = sites.copy()
    coverage["eligible_hours"] = coverage.site.map(counts).fillna(0).astype(int)
    complete = counts[counts.eq(len(HOURS))].index
    pairs = matches[matches.site.isin(complete)].sort_values(["site", "hour_utc"]).reset_index(drop=True)
    if pairs.empty or any(aqs.role(r, c) != "evaluation" for r, c in zip(pairs.row_0, pairs.col_0)):
        raise ValueError("Invalid held stations")
    return pairs, coverage


def read_pairs(archive, sites):
    if native.digest(archive) != aqs.ARCHIVE_SHA256:
        raise ValueError("Expected original EPA ozone archive")
    with ZipFile(archive) as z:
        if z.namelist() != [aqs.CSV]:
            raise ValueError("Changed contents")
        with z.open(aqs.CSV) as stream:
            reader = csv.reader(io.TextIOWrapper(stream, encoding="latin1", newline=""))
            cols = next(reader)
            date, timecol, state, county, site = [cols.index(k) for k in
                ("Date GMT", "Time GMT", "State Code", "County Code", "Site Num")]
            selected, times = set(sites.site), {f"{h:02d}:00" for h in HOURS}
            rows = [r for r in reader if r[date] == "2016-06-10" and r[timecol] in times
                    and "-".join([r[state], r[county], r[site]]) in selected]
    return eligible(pd.DataFrame(rows, columns=cols), sites)


def summarize(pairs):
    """Recompute the same metrics from portable held station rows, without the model."""
    pairs = pairs.sort_values(["site", "hour_utc"]).reset_index(drop=True)
    group = pairs.groupby("site")
    if pairs.empty or any(tuple(x) != HOURS for _, x in group.hour_utc):
        raise ValueError("Incomplete or repeated station hours")
    if not pairs.default_ppb.equals(pairs.original_ppb):
        raise ValueError("Unexpected default")
    sums, peaks, hours = [], [], []
    observed = group.observed_ppb.max()
    at = pairs.loc[group.observed_ppb.idxmax()].set_index("site").hour_utc
    for name in ARMS:
        column = name + "_ppb"
        error = pairs[column] - pairs.observed_ppb
        if not np.isfinite(error).all():
            raise ValueError("Non-finite anomaly")
        highest = group[column].max()
        when = pairs.loc[group[column].idxmax()].set_index("site").hour_utc
        delta, lag = highest - observed, when - at
        peaks.append(pd.DataFrame(dict(arm=name, observed_peak_ppb=observed, model_peak_ppb=highest,
            observed_hour=at, model_hour=when, peak_error_ppb=delta, lag_hours=lag)).reset_index())
        sums.append(dict(arm=name, sites=len(at), station_hours=len(error),
            rmse_ppb=np.sqrt((error**2).mean()), mae_ppb=error.abs().mean(), bias_ppb=error.mean(),
            peak_mae_ppb=delta.abs().mean(), peak_time_mae_h=lag.abs().mean()))
        for hour, e in error.groupby(pairs.hour_utc):
            hours.append(dict(arm=name, hour_utc=hour, sites=len(e), rmse_ppb=np.sqrt((e**2).mean()),
                              mae_ppb=e.abs().mean(), bias_ppb=e.mean()))
    scores = pd.DataFrame(sums)
    for ref in ("original", "fixed"):
        scores["rmse_minus_" + ref] = scores.rmse_ppb - scores.loc[scores.arm == ref, "rmse_ppb"].item()
    return scores, pd.concat(peaks, ignore_index=True), pd.DataFrame(hours)


def main(root, work, prior, output):
    fields, sites, checks = validated_fields(root, work, prior)
    pairs, coverage = read_pairs(root / "checks/hourly_44201_2016.zip", sites)
    for arm in ARMS:
        pairs[arm + "_ppb"] = fields[arm][pairs.hour_utc - 2, pairs.row_0, pairs.col_0]
    scores, peaks, hourly = summarize(pairs)
    output.mkdir(parents=True)
    for name, df in zip(("pairs", "coverage", "metrics", "peaks", "hourly"),
                        (pairs, coverage, scores, peaks, hourly)):
        df.to_csv(output / (name + ".csv"), index=False, lineterminator="\n")
    native.save(output / "verification.json", dict(archive=aqs.ARCHIVE_SHA256, window=native.WINDOW_SHA,
        decision=native.DECISION_SHA, frozen=len(sites), complete=pairs.site.nunique(), runs=checks,
        default_uses="original", date_utc="2016-06-10", independent_episodes_added=0))
    print(scores.to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "work", "prior", "output"):
        cli.add_argument(name, type=Path)
    main(**vars(cli.parse_args()))
