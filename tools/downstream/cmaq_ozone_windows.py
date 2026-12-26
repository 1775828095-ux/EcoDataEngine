"""Preflight 2018 Texas ozone hours for four fixed CMAQ windows. No solver scores."""
import argparse
import json
from pathlib import Path

import pandas as pd

if __package__:
    from . import camx_ozone as aqs
else:
    import camx_ozone as aqs

WINDOWS = tuple(pd.Timestamp(2018, m, 15, tz="UTC") for m in (1, 4, 7, 10))
ROLES = ("development", "review", "holdout")
HERE = Path(__file__).resolve().parents[2] / "docs/validation/downstream/followup/cmaq4"


def coverage(data):
    if (data.empty or data.duplicated(aqs.KEY).any() or not set(data.role).issubset(ROLES)
            or str(data.start_utc.dt.tz) != "UTC" or str(data.end_utc.dt.tz) != "UTC"
            or not data.start_utc.eq(data.start_utc.dt.floor("h")).all()
            or not (data.end_utc - data.start_utc).eq(aqs.ONE_HOUR).all()):
        raise ValueError("Invalid, duplicate or unanchored station hour")
    sites = data[["site", "role", "latitude", "longitude", "datum"]].drop_duplicates()
    if sites.site.duplicated().any():
        raise ValueError("Monitor changed role, position or datum")
    days = []
    for start in WINDOWS:
        obs = data.loc[data.start_utc.between(start, start + 24*aqs.ONE_HOUR, inclusive="left")]
        prologue = data.loc[data.end_utc == start]
        counts = obs.groupby("site").size()
        daily = sites.copy()
        daily["start"] = start.isoformat()
        daily["hours"] = daily.site.map(counts).fillna(0).astype(int)
        # Previous hour can be used for research hindcasts only. Check actual
        # reporting latency separately before making any forecast claim.
        daily["initial_available"] = daily.site.isin(prologue.site) & daily.role.eq("development")
        days.append(daily)
    return pd.concat(days, ignore_index=True).sort_values(["start", "role", "site"]).reset_index(drop=True)


def summarize(panel):
    if (set(panel.start) != {w.isoformat() for w in WINDOWS}
            or not panel.hours.between(0, 24).all() or not panel.hours.eq(panel.hours.astype(int)).all()
            or panel.duplicated(["site", "start"]).any() or not set(panel.role).issubset(ROLES)
            or not panel.groupby("site").size().eq(4).all()
            or panel[["site", "role", "latitude", "longitude", "datum"]].drop_duplicates().site.duplicated().any()
            or panel.loc[panel.role != "development", "initial_available"].any()):
        raise ValueError("Inconsistent windows or cross-role inclusion")
    details = []
    for date, group in panel.groupby("start"):
        held = group[group.role == "holdout"]
        details.append(dict(start=date, previous_hour_development=int(group.initial_available.sum()),
                            review_complete=int(((group.role == "review") & group.hours.eq(24)).sum()),
                            holdout_sites=len(held), holdout_with_hours=int(held.hours.gt(0).sum()),
                            holdout_hours=int(held.hours.sum()), holdout_complete=int(held.hours.eq(24).sum())))
    held = panel[panel.role == "holdout"]
    return dict(windows=details, unique_sites=panel.site.nunique(), holdout_sites=held.site.nunique(),
                all_four_complete=int(held.groupby("site").hours.min().eq(24).sum()),
                complete_station_days=int(held.hours.eq(24).sum()), holdout_hours=int(held.hours.sum()))


def prepare(archive):
    raw, total = aqs.read_texas(archive, year=2018)
    cleaned = aqs.clean(raw, year=2018)
    panel = coverage(cleaned)
    info = dict(archive="https://aqs.epa.gov/aqsweb/airdata/hourly_44201_2018.zip",
                sha256=aqs.digest(archive), input_rows=total, texas_rows=len(raw), eligible=len(cleaned),
                coverage=summarize(panel))
    return panel, info


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("dest", type=Path)
    opts = cli.parse_args()
    panel, info = prepare(opts.archive)
    opts.dest.mkdir(exist_ok=True, parents=True)
    panel.to_csv(opts.dest / "aqs_hours.csv", lineterminator="\n", index=False)
    report = json.dumps(info, allow_nan=False, indent=2) + "\n"
    (opts.dest / "aqs.json").write_text(report, encoding="utf8")
    print(report)
