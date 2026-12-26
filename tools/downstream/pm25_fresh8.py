"""Freeze new July-June EPA panels before calculating any scores.

Run with PYTHONPATH=src;.;tools;tools/downstream and the collab-followup
data directory. Read with panel(root/"round8/fresh8"). After the first
freeze, --earlier appends a separate 2000-2007 archive review.
"""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pm25_midyear8 import ROOT, match
from pm25_unused7 import digest, exclusions, extend

FOLDER = ROOT / "fresh"
YEARS = range(2025, 2008, -1)
EARLIER = range(2008, 2000, -1)
ROLES = ("target", "first", "second")
KEYS = ("year", "site", "role", "aqs", "latitude", "longitude", "poc", "paired_days",
        "last_fit", "first_confirmation", "first_evaluation")


def prior_sites(root):
    blocked = exclusions(root / "round2")
    for label, count in [("repeat", 1), ("reserve", 22)]:
        with (ROOT / label / "roster.csv").open(encoding="utf8", newline="") as stream:
            ids = [(int(r["aqs"]), (float(r["latitude"]), float(r["longitude"])))
                   for r in csv.DictReader(stream)]
        extend(blocked, ids, count)
    if len(blocked) != 570:
        raise ValueError("Missing previously evaluated stations or donors")
    return blocked


def archives(root):
    versions = {}
    for panel_name in ("known", "repeat"):
        records = json.loads((ROOT / panel_name / "sources.json").read_bytes())
        versions.update({int(year): row["sha256"] for year, row in records.items()})
    paths = {}
    for year in range(2025, 2007, -1):
        location = ("round2" if year >= 2022 else "round4/air" if year >= 2018 else
                    "round6/air" if year >= 2013 else "round7/unused")
        path = root / location / f"daily_88101_{year}.zip"
        if digest(path) != versions[year]:
            raise ValueError(f"Changed source {path.name}")
        paths[year] = path
    return paths, versions


def screen(source, output):
    """All stations, same raw requirements as check_air_holdout.prepare."""
    keep = ["State Code", "POC", "Latitude", "Longitude", "Method Name", "Arithmetic Mean", "Date Local"]
    fields = keep + ["County Code", "Site Num", "Parameter Code", "Sample Duration", "Datum",
                     "Pollutant Standard", "Units of Measure", "Event Type", "Observation Percent"]
    pieces = []
    for rows in pd.read_csv(source, usecols=fields, keep_default_na=False, chunksize=50000, low_memory=False):
        mask = (rows["Parameter Code"].eq(88101) & rows["Sample Duration"].eq("24-HR BLK AVG")
                & rows.Datum.eq("WGS84") & rows["Pollutant Standard"].eq("PM25 24-hour 2012")
                & rows["Units of Measure"].eq("Micrograms/cubic meter (LC)")
                & rows["Event Type"].isin(["None", "Included"])
                & rows["Observation Percent"].eq(100) & rows["Arithmetic Mean"].ge(0))
        part = rows.loc[mask, keep].copy()
        # Some older archives contain text station codes outside the retained
        # rows. Parse only eligible codes and fail on any invalid one.
        part["State Code"] = part["State Code"].astype("int64")
        part["aqs"] = (part["State Code"] * 10**7 + rows.loc[mask, "County Code"].astype("int64") * 10000
                       + rows.loc[mask, "Site Num"].astype("int64"))
        pieces.append(part)
    pd.concat(pieces, ignore_index=True).to_csv(output, index=False)


def select(data, year, blocked, support):
    data = data[~data.duplicated(["aqs", "POC", "date"], keep=False)]
    by = data.groupby(["aqs", "POC"], sort=True)
    choices = by[["State Code", "Latitude", "Longitude"]].first()
    choices["count"] = by.size()
    stable = by[["Latitude", "Longitude", "Method Name"]].nunique().eq(1).all(axis=1)
    picks = choices[stable & choices["count"].ge(290)]
    picks = picks.sort_values("count", ascending=False, kind="stable").reset_index()
    picks = picks.drop_duplicates("aqs").drop_duplicates(["Latitude", "Longitude"]).sort_values("aqs")
    prior_ids, prior_xy = zip(*blocked)
    allowed = ~picks.aqs.isin(prior_ids) & ~pd.MultiIndex.from_frame(
        picks[["Latitude", "Longitude"]]).isin(prior_xy)
    picks = picks.loc[allowed].set_index("aqs")
    # Count neighbours before allocating sites to triples. This separates
    # missing geographical support from an insufficient common date range.
    counts = Counter()
    for _, group in picks.groupby("State Code"):
        lat, lon = np.deg2rad(group[["Latitude", "Longitude"]].to_numpy()).T
        h = (np.sin(np.subtract.outer(lat, lat)/2)**2
             + np.outer(np.cos(lat), np.cos(lat)) * np.sin(np.subtract.outer(lon, lon)/2)**2)
        km = 12742 * np.arcsin(np.sqrt(h))
        counts.update(np.minimum(2, ((km >= .5) & (km <= 100)).sum(axis=1)))
    support.append((year, len(picks), counts[0], counts[1], counts[2]))
    used, sequence, candidates = set(), Counter(), []
    for site, target in picks.iterrows():
        if site in used:
            continue
        state = int(target["State Code"])
        free = picks.loc[~picks.index.isin(used) & picks["State Code"].eq(state)]
        lat, lon = np.deg2rad(free.Latitude), np.deg2rad(free.Longitude)
        phi, lam = np.deg2rad([target.Latitude, target.Longitude])
        h = np.sin((lat-phi)/2)**2 + np.cos(phi)*np.cos(lat)*np.sin((lon-lam)/2)**2
        km = 12742 * np.arcsin(np.sqrt(h))
        closest = km[km.between(.5, 100)].nsmallest(2)
        if len(closest) < 2:
            continue
        ids = [site, *closest.index]
        triple = free.loc[ids, ["Latitude","Longitude"]].rename(columns=str.lower).reset_index()
        triple["role"] = ROLES
        frame, instruments = match(data.loc[data.aqs.isin(ids)], triple, year, len(candidates))
        if frame is None:
            continue
        frame.attrs["poc"] = instruments.split("|")
        candidates.append((sequence[state], state, frame, float(closest.max())))
        sequence[state] += 1
        used.update(ids)
    chosen = sorted(candidates, key=lambda row: row[:2])[:16]
    frames = [row[2] for row in chosen]
    info = dict(start=f"{year-1}-07-01", end=f"{year}-06-30", filtered=len(data),
                excluded=len(blocked), eligible_sites=len(picks), targets=len(frames),
                states=len({row[1] for row in chosen}), donors=2*len(frames), paired_days=sum(map(len, frames)),
                max_radius_km=round(max(r[3] for r in chosen), 3) if frames else None)
    extend(blocked, [p for frame in frames for p in frame.attrs["sites"]], len(frames))
    return frames, info


def freeze(directory, blocked, versions, *, years=YEARS, folder=FOLDER):
    dest = directory / "panels"
    dest.mkdir(exist_ok=True)
    prior_hash = hashlib.sha256(json.dumps(sorted(blocked)).encode()).hexdigest()
    later, windows, roster, support = None, {}, [], []
    for y in [*years, years[-1]-1]:
        current = pd.read_csv(directory / f"{y}.csv", keep_default_na=False)
        current["date"] = pd.to_datetime(current["Date Local"])
        if not current.date.dt.year.eq(y).all():
            raise ValueError(f"Wrong annual dates for {y}")
        if later is not None:
            year = y + 1
            halves = [current[current.date.dt.month >= 7], later]
            data = pd.concat([h for h in halves if len(h)] or [later], ignore_index=True)
            frames, info = select(data, year, blocked, support)
            info["files"] = {}
            for site, frame in enumerate(frames, 1):
                path = dest / f"{year}-{site}.csv"
                frame.to_csv(path, index=False, lineterminator="\n")
                info["files"][path.name] = digest(path)
                for role, (aqs, (lat, lon)), poc in zip(ROLES, frame.attrs["sites"], frame.attrs["poc"], strict=True):
                    roster.append([year, site, role, f"{aqs:09d}", lat, lon, poc, len(frame),
                                   *[str(frame.grid_time.iloc[i].date()) for i in (59, -120, -60)]])
            windows[year] = info
            print(year, "targets", len(frames), "paired days", info["paired_days"], flush=True)
        later = current[current.date.dt.month < 7].copy()
    roster_text = pd.DataFrame(roster, columns=KEYS).to_csv(index=False, lineterminator="\n")
    manifest = dict(prior_count=570, prior_sha256=prior_hash, archive_sha256=versions,
                    roster_sha256=hashlib.sha256(roster_text.encode()).hexdigest(),
                    windows=windows, targets=len(roster)//3, paired_days=sum(i["paired_days"] for i in windows.values()))
    counts = pd.DataFrame(support, columns=["year", "eligible_sites", "no_donor", "one_donor", "two_or_more"])
    folder.mkdir(parents=True, exist_ok=True)
    for name, content in [("roster.csv", roster_text), ("manifest.json", json.dumps(manifest, indent=2)+"\n"),
                          ("donor_support.csv", counts.to_csv(index=False, lineterminator="\n"))]:
        path = folder / name
        if path.exists() and path.read_bytes() != content.encode():
            raise ValueError(f"Cannot replace frozen {name}")
        if not path.exists():
            path.write_bytes(content.encode())


def panel(directory, *, earlier=False):
    """Read only frozen raw predictors, observations and provenance. No scores."""
    folder = FOLDER / "earlier" if earlier else FOLDER
    directory = Path(directory) / "earlier" if earlier else Path(directory)
    manifest = json.loads((folder / "manifest.json").read_bytes())
    path = folder / "roster.csv"
    if digest(path) != manifest["roster_sha256"]:
        raise ValueError("Frozen roster changed")
    roster = pd.read_csv(path)
    for year in (EARLIER if earlier else YEARS):
        frames, info = [], manifest["windows"][str(year)]
        for site in range(1, info["targets"] + 1):
            path = Path(directory) / "panels" / f"{year}-{site}.csv"
            if digest(path) != info["files"][path.name]:
                raise ValueError(f"Frozen frame changed for {year} / {site}")
            frame = pd.read_csv(path, dtype={"station":str}, parse_dates=["grid_time"], float_precision="round_trip")
            rows = roster[(roster.year == year) & (roster.site == site)]
            if list(rows.role) != list(ROLES) or not rows.paired_days.eq(len(frame)).all():
                raise ValueError("Wrong triple or common support")
            frame.attrs.update(pollutant="PM25", sites=[(int(t.aqs), (float(t.latitude), float(t.longitude)))
                                                       for t in rows.itertuples()])
            frames.append(frame)
        yield year, frames, info


def historical(root, blocked):
    """The original panel remains immutable. 2008 joins only as the upper half."""
    frozen = json.loads((FOLDER / "manifest.json").read_bytes())
    if (frozen["targets"] or len(blocked) != frozen["prior_count"]
            or hashlib.sha256(json.dumps(sorted(blocked)).encode()).hexdigest() != frozen["prior_sha256"]):
        raise ValueError("Reconcile earlier exclusions before appending years")
    directory = root / "round8/fresh8/earlier"
    versions = {}
    durations = []
    for year in range(2008, 1999, -1):
        path = (root / "round7/unused" if year == 2008 else directory) / f"daily_88101_{year}.zip"
        versions[year] = digest(path)
        if year == 2008 and versions[year] != frozen["archive_sha256"]["2008"]:
            raise ValueError("2008 archive mismatch")
        if year != 2008:
            rows = pd.read_csv(path, usecols=["Sample Duration"], keep_default_na=False)
            labels = rows["Sample Duration"]
            durations.append((year, len(rows), int(labels.eq("24 HOUR").sum()),
                              int(labels.eq("24-HR BLK AVG").sum())))
        screen(path, directory / f"{year}.csv")
    freeze(directory, blocked, versions, years=EARLIER, folder=FOLDER / "earlier")
    counts = pd.DataFrame(durations, columns=["year", "rows", "24 HOUR", "24-HR BLK AVG"])
    path = FOLDER / "earlier/durations.csv"
    content = counts.to_csv(index=False, lineterminator="\n").encode()
    if path.exists() and path.read_bytes() != content:
        raise ValueError("Changed archived duration labels")
    if not path.exists():
        path.write_bytes(content)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--earlier", action="store_true")
    args = parser.parse_args()
    root = args.root
    directory = root / "round8/fresh8"
    directory.mkdir(exist_ok=True, parents=True)
    blocked = prior_sites(root)
    if args.earlier:
        historical(root, blocked)
    else:
        paths, versions = archives(root)
        for year, archive in paths.items():
            screen(archive, directory / f"{year}.csv")
        freeze(directory, blocked, versions)
