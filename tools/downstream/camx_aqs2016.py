"""Check the public CAMx 2016 first hour against external EPA AQS observations."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import xarray as xr

if __package__:
    from .camx_extract import grid_cells
    from .camx_ozone import digest
    from .camx_public import PREFIX, read_ozone
else:
    from camx_extract import grid_cells
    from camx_ozone import digest
    from camx_public import PREFIX, read_ozone

CSV = "hourly_44201_2016.csv"
START = pd.Timestamp("2016-06-10T00:00:00Z")
HOUR = pd.Timedelta(hours=1)
ARCHIVE_SHA256 = "241515ed36c0b61381dd7b5086c319f1e43928adfe7e515fed5579d88e835b44"
PLAN = Path(__file__).resolve().parents[2] / "docs/validation/downstream/camx/initial_review_2016.md"
PLAN_SHA256 = "2f7dd6afa529f8329e432c51628017e9e9a34cb5273ec6a73dd7223044cc392b"


def observations(archive, prior_split=False):
    """Stream the year. Filter strictly on UTC fields, never local clock."""
    with ZipFile(archive) as z:
        if z.namelist() != [CSV]:
            raise ValueError("Expected the single EPA hourly 44201 CSV")
        with z.open(CSV) as stream:
            reader = csv.reader(io.TextIOWrapper(stream, encoding="latin1", newline=""))
            columns = next(reader)
            i, j = columns.index("Date GMT"), columns.index("Time GMT")
            rows = [row for row in reader if (row[i] == "2016-06-10" and row[j] == "00:00")
                    or (prior_split and row[i] == "2016-06-09" and row[j] == "23:00")]
    return pd.DataFrame(rows, columns=columns)


def clean(frame, start=START):
    keep = (frame["Date GMT"].eq(start.strftime("%Y-%m-%d")) & frame["Time GMT"].eq(start.strftime("%H:%M"))
            & frame["State Code"].str.fullmatch(r"\d{2}") & frame["County Code"].str.fullmatch(r"\d{3}")
            & frame["Site Num"].str.fullmatch(r"\d{4}") & frame["Parameter Code"].eq("44201")
            & frame["POC"].eq("1") & frame["Qualifier"].str.strip().eq("")
            & frame["Method Type"].isin(["FEM", "FRM"])
            & frame["Datum"].isin(["NAD83", "WGS84"])
            & frame["Units of Measure"].eq("Parts per million"))
    data = frame.loc[keep]
    records = pd.DataFrame({
        "site": data["State Code"] + "-" + data["County Code"] + "-" + data["Site Num"],
        "state": data["State Code"], "latitude": pd.to_numeric(data.Latitude, errors="coerce"),
        "longitude": pd.to_numeric(data.Longitude, errors="coerce"), "datum": data.Datum,
        "observed_ppb": pd.to_numeric(data["Sample Measurement"], errors="coerce") * 1000,
    })
    valid = (records.latitude.between(-90, 90) & records.longitude.between(-180, 180)
             & np.isfinite(records.observed_ppb))
    return records.loc[valid].drop_duplicates("site", keep=False).reset_index(drop=True)


def metrics(pairs):
    return {"sites": len(pairs), "cells": len(pairs[["row_0", "col_0"]].drop_duplicates()),
            "observed_ppb": float(pairs.observed_ppb.mean()), "model_ppb": float(pairs.model_ppb.mean()),
            "bias_ppb": float(pairs.delta_ppb.mean()), "mae_ppb": float(pairs.delta_ppb.abs().mean()),
            "rmse_ppb": float(np.sqrt((pairs.delta_ppb ** 2).mean()))}


def role(row, col):
    key = f"camx-2016-06-10/36km/{row}/{col}".encode("ascii")
    index = int.from_bytes(hashlib.sha256(key).digest(), "big") % 5
    return ("evaluation", "review", "development", "development", "development")[index]


def split(sites, prior):
    both = pd.concat([sites, prior], ignore_index=True)
    moved = both.groupby("site")[["latitude", "longitude", "datum"]].nunique().gt(1).any(axis=1)
    exclude = moved.index[moved]
    return (sites.loc[~sites.site.isin(exclude)].copy(),
            prior.loc[~prior.site.isin(exclude)].copy(), len(exclude))


def interior(ds, sites, start):
    mapped, grid = grid_cells(ds, sites, subset=True)
    inner = mapped.loc[mapped.row_0.between(1, ds.sizes["ROW"] - 2)
                       & mapped.col_0.between(1, ds.sizes["COL"] - 2)].copy()
    inner["start_utc"], inner["end_utc"] = start, start + HOUR
    counts = {"outside_grid": len(sites) - len(mapped), "perimeter": len(mapped) - len(inner),
              "inside": len(inner)}
    return inner, grid, counts


def groups(sites, prior):
    result = {}
    for name, source in (("development", prior), ("review", prior), ("evaluation", sites)):
        roles = [role(r, c) for r, c in zip(source.row_0, source.col_0)]
        members = source.loc[np.array(roles, dtype=object) == name].copy()
        start = START if name == "evaluation" else START - HOUR
        if members.empty or not (members.start_utc.eq(start) & members.end_utc.eq(start + HOUR)).all():
            raise ValueError(f"Empty group or wrong interval for {name}")
        result[name] = members
    if pd.concat(result.values()).site.duplicated().any():
        raise ValueError("Overlapping monitor groups")
    return result


def compare(run, archive, output, prior_split=False):
    receipt = json.loads((run / "run.json").read_text(encoding="utf8"))
    if not receipt["completed"] or receipt["scope"] not in ("master_only_first_hour", "first_hour_check"):
        raise ValueError("Require a completed 2016 first-hour run")
    day, = receipt["days"]
    path = run / "outputs" / (PREFIX + "20160610.avrg.grd01.nc")
    if (day["exit_code"] != 0 or day["date"] != "20160610"
            or day["ozone"][0]["sha256"] != digest(path)
            or day["runlog_sha256"] != digest(run / "outputs" / (PREFIX + "20160610.out"))):
        raise ValueError("Changed or incomplete native output")
    ozone = read_ozone(path, 10, 1, 1)[0, 0]
    source_sha = digest(archive)
    if source_sha != ARCHIVE_SHA256:
        raise ValueError("Changed EPA 2016 archive")
    if prior_split and receipt["scope"] != "master_only_first_hour":
        raise ValueError("The prior split is fixed to a master-only run")
    if prior_split and hashlib.sha256(PLAN.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != PLAN_SHA256:
        raise ValueError("Changed 2016 split plan")
    frame = observations(archive, prior_split)
    sites = clean(frame)
    summary = {"scope": receipt["scope"], "source": archive.name, "source_sha256": source_sha,
               "run_sha256": digest(run / "run.json"), "eligible": len(sites),
               "hour_rows": int(frame["Date GMT"].eq("2016-06-10").sum()),
               "historical_calibration_isolation_confirmed": False}
    with xr.open_dataset(path, decode_times=False) as ds:
        if prior_split:
            prior = clean(frame, START - HOUR)
            n_prior = len(prior)
            sites, prior, moved = split(sites, prior)
            past, _, prior_counts = interior(ds, prior, START - HOUR)
        pairs, grid, counts = interior(ds, sites, START)
    summary.update(grid=grid, **counts)
    if prior_split:
        assigned = groups(pairs, past)
        pairs = assigned["evaluation"]
        summary.update(plan_sha256=PLAN_SHA256,
                       moved_sites_removed=moved,
                       prior={"hour_rows": int(frame["Date GMT"].eq("2016-06-09").sum()),
                              "eligible": n_prior, **prior_counts}, groups={}, correction_run=False)
    if pairs.empty:
        raise ValueError("No interior monitors")
    pairs["model_ppb"] = ozone[pairs.row_0, pairs.col_0]
    pairs["delta_ppb"] = pairs.model_ppb - pairs.observed_ppb
    rows = [{"area": "all", **metrics(pairs)}]
    for label, subset in [("Texas", pairs.loc[pairs.state == "48"]),
                          ("outside_Texas", pairs.loc[pairs.state != "48"])]:
        if len(subset):
            rows.append({"area": label, **metrics(subset)})
    states = [{"state": code, **metrics(frame)} for code, frame in pairs.groupby("state")]
    output.mkdir(parents=True, exist_ok=False)
    if prior_split:
        for name, data in assigned.items():
            target = output / name
            target.mkdir()
            path = target / ("pairs.csv" if name == "evaluation" else "prior.csv")
            data.to_csv(path, index=False)
            summary["groups"][name] = {"sites": len(data), "cells": len(data[["row_0", "col_0"]].drop_duplicates()),
                                       "sha256": digest(path)}
    else:
        pairs.to_csv(output / "pairs.csv", index=False)
    pd.DataFrame(rows).to_csv(output / "regions.csv", index=False, float_format="%.6f", lineterminator="\n")
    pd.DataFrame(states).to_csv(output / "states.csv", index=False, float_format="%.6f", lineterminator="\n")
    (output / "scope.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("run", "archive", "output"):
        cli.add_argument("--" + field, required=True, type=Path)
    cli.add_argument("--prior-split", action="store_true",
                     help="Freeze separate previous-hour groups and score only held-out cells")
    args = cli.parse_args()
    compare(args.run, args.archive, args.output, args.prior_split)
