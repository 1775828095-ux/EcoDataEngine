"""Prepare Texas O3 observation windows without touching CAMx or any model selection.

AQS times mark the beginning of a one-hour sampling interval.  Proposed
06:00 UTC starts must be checked against resolved TCEQ scenario controls.
The files in holdout/ are for independent assessment only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

ARCHIVE = "hourly_44201_2019"
MONTHS = (5, 7, 9)
KEY = ["site", "start_utc"]
ONE_HOUR = pd.Timedelta(hours=1)
METHODS = ("original", "fixed", "approved", "all_corrected")
SOURCE = "https://aqs.epa.gov/aqsweb/airdata/" + ARCHIVE + ".zip"
COLUMNS = ["State Code", "County Code", "Site Num", "Parameter Code", "POC",
           "Latitude", "Longitude", "Datum", "Date GMT", "Time GMT", "Sample Measurement",
           "Units of Measure", "Qualifier", "Method Type"]


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read_texas(archive: Path, *, year=2019):
    """Read just the Texas rows into memory.  Refuse partial or ambiguous archives."""
    member = f"hourly_44201_{year}.csv"
    chunks, total = [], 0
    with ZipFile(archive) as z:
        if z.namelist() != [member]:
            raise ValueError(f"Expected the single original EPA {year} hourly O3 CSV")
        with z.open(member) as stream:
            for block in pd.read_csv(stream, usecols=COLUMNS, dtype=str, keep_default_na=False,
                                     chunksize=100_000, encoding="latin1"):
                total += len(block)
                texas = block.loc[block["State Code"] == "48"]
                if len(texas):
                    chunks.append(texas.copy())
    if not chunks:
        raise ValueError("No Texas observations")
    return pd.concat(chunks, ignore_index=True), total


def clean(frame, *, year=2019):
    """Conservative, predeclared POC and QC filter. Never average colocated records."""
    valid = (
        frame["State Code"].eq("48") & frame["County Code"].str.fullmatch(r"\d{3}") &
        frame["Site Num"].str.fullmatch(r"\d{4}") & frame["Parameter Code"].eq("44201") &
        frame["POC"].eq("1") & frame["Units of Measure"].eq("Parts per million") &
        frame["Datum"].isin(["NAD83", "WGS84"]) & frame["Qualifier"].str.strip().eq("") &
        frame["Method Type"].isin(["FEM", "FRM"])
    )
    d = frame.loc[valid]
    out = pd.DataFrame({
        "site": "TX-" + d["County Code"] + "-" + d["Site Num"],
        "latitude": pd.to_numeric(d["Latitude"], errors="coerce"),
        "longitude": pd.to_numeric(d["Longitude"], errors="coerce"),
        "datum": d["Datum"],
        "start_utc": pd.to_datetime(d["Date GMT"] + " " + d["Time GMT"],
                                    format="%Y-%m-%d %H:%M", utc=True, errors="coerce"),
        "o3_ppb": pd.to_numeric(d["Sample Measurement"], errors="coerce") * 1000,
    })
    finite = np.isfinite(out["o3_ppb"]) & out.latitude.between(25, 37) & out.longitude.between(-107, -93)
    out = out.loc[finite & (out.start_utc.dt.minute == 0) & (out.start_utc.dt.year == year)].copy()
    out["end_utc"] = out.start_utc + ONE_HOUR
    out = out.drop_duplicates(KEY, keep=False)
    meta = out[["site", "latitude", "longitude", "datum"]].drop_duplicates()
    stable = meta.drop_duplicates("site", keep=False)
    out = out.loc[out.site.isin(stable.site)].copy()
    if out.empty:
        raise ValueError("No complete, stationary ozone monitor records")
    # Use geographic cells instead of instrument numbers to keep collocated sites together.
    cells = (np.floor(out.latitude * 4).astype(int).astype(str) + "/" +
             np.floor(out.longitude * 4).astype(int).astype(str))
    buckets = {key: int(hashlib.sha256(("tx19/v1/" + key).encode()).hexdigest(), 16) % 5
               for key in cells.unique()}
    out["role"] = cells.map(buckets).map({0: "holdout", 1: "review", 2: "development",
                                          3: "development", 4: "development"})
    return out.sort_values(KEY).reset_index(drop=True)


def windows(development):
    """Choose events using only preceding complete days of development sites."""
    if set(development.role) != {"development"}:
        raise ValueError("Episode selection requires development sites only")
    # 06:00 UTC is a proposed case boundary; it is not inferred from a file's local timezone.
    day = (development.start_utc - 6 * ONE_HOUR).dt.floor("D") + 6 * ONE_HOUR
    maxima = development.groupby(["site", day.rename("day")]).o3_ppb.agg(["count", "max"])
    daily = maxima.loc[maxima["count"] == 24].groupby("day")["max"].agg(["count", "median"])
    daily.index = daily.index + pd.Timedelta(days=1)
    result = []
    for month in MONTHS:
        dates = daily.loc[(daily.index.month == month) & (daily.index.day >= 4) &
                          (daily.index.day <= 24) & (daily["count"] >= 8)]
        if dates.empty:
            raise ValueError(f"No supported development window for month {month}")
        # With sorted timestamps idxmax returns the earliest date in a tie.
        result.append(dates["median"].idxmax())
    return result


def prepare(archive: Path, work: Path):
    raw, total = read_texas(archive)
    data = clean(raw)
    obs = {role: data.loc[data.role.eq(role)] for role in ("development", "review", "holdout")}
    if any(frame.empty for frame in obs.values()):
        raise ValueError("Need disjoint development, review and held-out sites")
    starts = windows(obs["development"])
    work.mkdir(parents=True, exist_ok=False)
    rows, files = [], {}
    for t in starts:
        case = t.strftime("TX19-%m%d")
        row = {"case": case, "proposed_start_utc": t.isoformat(), "hours": 24,
               "native_run": "NOT_RUN", "score": "NOT_EVALUATED"}
        for role, frame in obs.items():
            # Development and review receive non-overlapping sites.  No future values
            # or validation sites enter the development export.
            if role == "holdout":
                part = frame.loc[frame.start_utc.between(t, t + 23 * ONE_HOUR)]
                counts = part.groupby("site").size()
                row["complete_held_sites"] = int(counts.eq(24).sum())
            else:
                part = frame.loc[(frame.start_utc >= t - 30 * 24 * ONE_HOUR) & (frame.end_utc <= t)]
                row[role + "_prior_hour_sites"] = int(part.end_utc.eq(t).sum())
            dest = work / role / f"{case}.csv"
            dest.parent.mkdir(exist_ok=True)
            part.to_csv(dest, index=False, lineterminator="\n")
            files[dest.relative_to(work).as_posix()] = digest(dest)
            row[role + "_sites"] = part.site.nunique()
            row[role + "_records"] = len(part)
        rows.append(row)
    result = {"source": SOURCE, "bytes": archive.stat().st_size, "sha256": digest(archive),
              "national_rows": total, "texas_rows": len(raw), "eligible_texas_rows": len(data),
              "sites": {role: frame.site.nunique() for role, frame in obs.items()},
              "cases": rows, "files": files, "native_solver_executed": False}
    (work / "manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    pd.DataFrame(rows).to_csv(work / "cases.csv", index=False, lineterminator="\n")
    return result


def pairs(observed, simulated):
    """Pair complete days only. No inference about source, solver success or delivery."""
    required = set(METHODS)
    if set(observed.role) != {"holdout"} or not required.issubset(simulated.method.unique()):
        raise ValueError("Require a held-out cohort and all four comparison routes")
    observed, simulated = observed.copy(), simulated.copy()
    for data in [observed, simulated]:
        for stamp in ("start_utc", "end_utc"):
            if any(pd.Timestamp(t).tzinfo is None for t in data[stamp]):
                raise ValueError("Use explicit time zones")
            data[stamp] = pd.to_datetime(data[stamp], utc=True)
        if not ((data.end_utc - data.start_utc).eq(ONE_HOUR).all()
                and data.start_utc.dt.floor("h").eq(data.start_utc).all()):
            raise ValueError("Expected hourly means with declared start and end")
        if not np.isfinite(data.o3_ppb).all():
            raise ValueError("Require finite ppb")
    if observed.duplicated(KEY).any() or simulated.duplicated(KEY + ["method"]).any():
        raise ValueError("Ambiguous site/time mapping")
    full = observed.groupby("site").filter(lambda x: len(x) == 24)
    if full.empty or full.start_utc.max() - full.start_utc.min() != 23 * ONE_HOUR:
        raise ValueError("Need at least one complete held-out station day")
    loc = full[["site", "latitude", "longitude", "datum"]].drop_duplicates()
    if loc.site.duplicated().any():
        raise ValueError("Moved evaluation station")
    sim = simulated.merge(loc, on=["site", "latitude", "longitude", "datum"],
                          how="inner", validate="many_to_one")
    wide = sim.pivot(index=KEY, columns="method", values="o3_ppb")
    joined = full.set_index(KEY).join(wide, how="left").sort_index()
    if set(wide) != set(simulated.method) or joined[wide.columns].isna().any().any():
        raise ValueError("Required station hours, coordinates or methods are missing")
    metrics = []
    for method in sorted(wide):
        delta = joined[method] - joined.o3_ppb
        peaks = joined.groupby(level="site")[[method, "o3_ppb"]].max()
        metrics.append({"method": method, "matched_hours": len(delta),
                        "rmse_ppb": float(np.sqrt((delta ** 2).mean())),
                        "bias_ppb": float(delta.mean()),
                        "peak_mae_ppb": float((peaks[method] - peaks.o3_ppb).abs().mean())})
    return joined.reset_index(), pd.DataFrame(metrics)


def frozen_holdout(work, case):
    manifest = json.loads((work / "manifest.json").read_text(encoding="utf8"))
    matches = [entry for entry in manifest["cases"] if entry["case"] == case]
    if len(matches) != 1:
        raise ValueError("Unknown frozen case")
    entry = matches[0]
    start = pd.Timestamp(entry["proposed_start_utc"])
    if (entry["hours"] != 24 or start.tzinfo is None or start.year != 2019
            or start.tz_convert("UTC").strftime("TX19-%m%d") != case):
        raise ValueError("Invalid frozen window")
    key = f"holdout/{case}.csv"
    if digest(work / key) != manifest["files"][key]:
        raise ValueError("Changed observation cohort")
    return work / key, start


def compare(work, case, model, output):
    cohort, _ = frozen_holdout(work, case)
    joined, metrics = pairs(pd.read_csv(cohort), pd.read_csv(model))
    output.mkdir(parents=True, exist_ok=False)
    joined.to_csv(output / "pairs.csv", index=False)
    metrics.to_csv(output / "numerical_only.csv", index=False)
    (output / "scope.json").write_text(json.dumps({
        "case": case, "source_table_sha256": digest(model), "heldout_sha256": digest(cohort),
        "verified_native_execution": False, "scope": "station table comparison only"
    }, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    plan = commands.add_parser("prepare")
    plan.add_argument("--archive", type=Path, required=True)
    plan.add_argument("--work", type=Path, required=True)
    score = commands.add_parser("compare")
    score.add_argument("--work", type=Path, required=True)
    score.add_argument("--case", required=True)
    score.add_argument("--model", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        print(json.dumps(prepare(args.archive, args.work), indent=2))
    else:
        compare(args.work, args.case, args.model, args.output)
