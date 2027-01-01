"""Freeze new PM2.5 targets without requiring both donors to be new to the network."""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pm25_fresh8 import (FOLDER, KEYS, ROLES, YEARS, archives, digest, extend, match,
                         prior_sites, screen)

DEST = FOLDER.parents[1] / "pm17"
REVISIONS = ("d19fd8e2bb42dc304c5192da05d4753b30a9a8f1", "869dfe5433643fc6d39f2d79f37653e1779b8d16")


def km(point, sites):
    a, b = np.deg2rad(point)
    x, y = np.deg2rad(sites).T
    h = np.sin((a-x)/2)**2 + np.cos(a)*np.cos(x)*np.sin((b-y)/2)**2
    return 12742 * np.arcsin(np.sqrt(h))


def select(data, year, previous, used):
    """Use no historical target (or donor) as a new target, allowing only donor reuse."""
    data = data[~data.duplicated(["aqs", "POC", "date"], keep=False)]
    by = data.groupby(["aqs", "POC"], sort=True)
    choices = by[["State Code", "Latitude", "Longitude"]].first()
    choices["count"] = by.size()
    stable = by[["Latitude", "Longitude", "Method Name"]].nunique().eq(1).all(axis=1)
    picks = choices[stable & choices["count"].ge(290)]
    picks = picks.sort_values("count", ascending=False, kind="stable").reset_index()
    xy = ["Latitude", "Longitude"]
    picks = picks.drop_duplicates("aqs").drop_duplicates(xy).set_index("aqs").sort_index()
    if used:
        ids, coords = zip(*used)
        picks = picks[~picks.index.isin(ids) & ~pd.MultiIndex.from_frame(picks[xy]).isin(coords)]
    prior, locations = zip(*previous)
    candidates, allocated, sequence = [], set(), Counter()
    counts = Counter()
    for site, target in picks.iterrows():
        if site in prior or site in allocated:
            continue
        origin = target[xy].to_numpy(float)
        distance = km(origin, locations).min()
        if not np.isfinite(distance) or distance < .5:
            continue
        state = int(target["State Code"])
        free = picks.loc[~picks.index.isin(allocated) & picks["State Code"].eq(state)]
        lengths = pd.Series(km(origin, free[xy].to_numpy(float)), index=free.index)
        closest = lengths[lengths.between(.5, 100)].nsmallest(2)
        if len(closest) != 2:
            counts["fewer_than_two_available"] += 1
            continue
        ids = [site, *closest.index]
        triple = free.loc[ids, xy].rename(columns=str.lower).reset_index()
        triple["role"] = ROLES
        frame, instruments = match(data.loc[data.aqs.isin(ids)], triple, year, len(candidates))
        if frame is None:
            counts[instruments] += 1
            continue
        frame.attrs.update(poc=instruments.split("|"), nearest_old_km=float(distance))
        candidates.append((sequence[state], state, frame))
        sequence[state] += 1
        allocated.update(ids)
    frames = [row[2] for row in sorted(candidates, key=lambda r: r[:2])[:16]]
    extend(used, [s for frame in frames for s in frame.attrs["sites"]], len(frames))
    return frames, dict(targets=len(frames), before_cap=len(candidates), rejected=dict(counts))


def unchanged(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Frozen results differ at {path}")
    else:
        path.write_bytes(data)


def freeze(root, work):
    """Read source files again, without looking at any model's performance."""
    previous = prior_sites(root)
    expected = json.loads((FOLDER / "manifest.json").read_bytes())
    prior_hash = hashlib.sha256(json.dumps(sorted(previous)).encode()).hexdigest()
    if prior_hash != expected["prior_sha256"]:
        raise ValueError("Old station set changed")
    paths, versions = archives(root)
    repo = DEST
    work.mkdir(exist_ok=True, parents=True)
    roster, used, windows = [], [], {}
    later = None
    for year in [*YEARS, YEARS[-1]-1]:
        cleaned = work / f"{year}.csv"
        screen(paths[year], cleaned)
        current = pd.read_csv(cleaned, keep_default_na=False)
        current["date"] = pd.to_datetime(current["Date Local"])
        if not current.date.dt.year.eq(year).all():
            raise ValueError("Incorrect EPA year")
        if later is not None:
            data = pd.concat([current[current.date.dt.month >= 7], later], ignore_index=True)
            y = year + 1
            frames, info = select(data, y, previous, used)
            info["files"] = {}
            for i, frame in enumerate(frames, 1):
                local = work / f"site-{y}-{i}.csv"
                unchanged(local, frame.to_csv(index=False, lineterminator="\n").encode())
                info["files"][local.name] = digest(local)
                for role, (aqs, (lat, lon)), poc in zip(ROLES, frame.attrs["sites"], frame.attrs["poc"], strict=True):
                    old = any(a == aqs or coord == (lat, lon) for a, coord in previous)
                    if role == "target" and old:
                        raise ValueError("Target already seen")
                    roster.append([y, i, role, f"{aqs:09d}", lat, lon, poc, len(frame),
                                   *[str(frame.grid_time.iloc[j].date()) for j in (59, -120, -60)], old,
                                   round(frame.attrs["nearest_old_km"], 6) if role == "target" else ""])
            windows[y] = info
            print(y, len(frames), flush=True)
        later = current[current.date.dt.month < 7].copy()
    rows = pd.DataFrame(roster, columns=[*KEYS, "old_network", "nearest_old_km"])
    unchanged(repo / "roster.csv", rows.to_csv(index=False, lineterminator="\n").encode())
    record = dict(plan_sha256=digest(repo / "plan.md"), prior_sha256=prior_hash, revisions=REVISIONS,
                  archive_sha256=versions, roster_sha256=digest(repo / "roster.csv"),
                  targets=len(rows)//3, windows=windows)
    unchanged(repo / "manifest.json", (json.dumps(record, indent=2)+"\n").encode())


def panel(work):
    frozen = json.loads((DEST / "manifest.json").read_bytes())
    if (digest(DEST / "plan.md") != frozen["plan_sha256"] or digest(DEST / "roster.csv") != frozen["roster_sha256"]
            or list(REVISIONS) != frozen["revisions"]):
        raise ValueError("Changed protocol")
    roster = pd.read_csv(DEST / "roster.csv", float_precision="round_trip")
    if (roster.aqs.duplicated().any() or roster.duplicated(["latitude", "longitude"]).any()
            or roster[roster.role == "target"].old_network.any() or len(roster) != 3*frozen["targets"]):
        raise ValueError("Duplicate location or historical target")
    for (year, site), rows in roster.groupby(["year", "site"], sort=False):
        local = work / f"site-{year}-{site}.csv"
        if digest(local) != frozen["windows"][str(year)]["files"][local.name]:
            raise ValueError("Input differs from frozen data")
        frame = pd.read_csv(local, parse_dates=["grid_time"], dtype={"station": str}, float_precision="round_trip")
        if (list(rows.role) != list(ROLES) or not rows.paired_days.eq(len(frame)).all()
                or not frame.grid_time.is_monotonic_increasing or frame.grid_time.duplicated().any()):
            raise ValueError("Changed role or common dates")
        frame.attrs.update(pollutant="PM25", sites=[(int(r.aqs), (r.latitude, r.longitude)) for r in rows.itertuples()])
        yield year, site, frame


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("work", type=Path)
    freeze(**vars(cli.parse_args()))
