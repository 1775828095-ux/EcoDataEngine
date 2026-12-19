"""Prepare a second GHCN station cohort without reading method scores.

Run with --source GHCN_precipitation_2007_2024.parquet --work NEW_DIRECTORY.
Use replay_environment_review.py --work NEW_DIRECTORY for paired experiments.
The source, station crosswalk and individual measurements stay outside Git.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# Freeze both inventories here so future changes to the initial study cannot
# silently change the set of eligible sites. Each box spans 8 degrees per axis.
PRIOR_YEARS = (2021, 2024)
PRIOR_BOXES = ((34, -121), (36, -106), (35, -94), (35, -82))
YEARS = (2017, 2023)
BOXES = ((42.1, -125), (44.1, -100), (26, -100), (26, -84))
TARGETS = 6


def records(source, year, fields):
    for i in range(source.num_row_groups):
        stats = source.metadata.row_group(i).column(source.schema.names.index("time_utc")).statistics
        if stats and stats.has_min_max and not str(stats.min)[:4] <= str(year) <= str(stats.max)[:4]:
            continue
        frame = source.read_row_group(i, columns=fields).to_pandas()
        yield frame[frame.time_utc.str.startswith(str(year) + "-", na=False)]


def within(frame, box):
    lat, lon = box
    return frame.latitude.between(lat, lat + 8) & frame.longitude.between(lon, lon + 8)


def previous_sites(source):
    """Exclude the entire old footprint, including auxiliary sites and moved IDs."""
    excluded = set()
    for year in PRIOR_YEARS:
        for frame in records(source, year, ["station_id", "time_utc", "latitude", "longitude"]):
            for box in PRIOR_BOXES:
                excluded.update(frame.loc[within(frame, box), "station_id"].dropna().unique())
    return excluded


def cohorts(source, excluded):
    used_ids, used_coords = set(), set()
    for year in YEARS:
        parts = []
        for frame in records(source, year, None):
            keep = (frame.observation_time_local.eq("0700") & frame.station_id.notna()
                    & ~frame.station_id.isin(excluded) & frame.precipitation.ge(0)
                    & np.isfinite(frame.precipitation))
            parts.append(frame.loc[keep])
        rows = pd.concat(parts, ignore_index=True)
        grouped = rows.groupby("station_id")
        days = grouped.time_utc.nunique()
        stable = ((days >= 320) & (days == grouped.size())
                  & (grouped.latitude.nunique(dropna=False) == 1)
                  & (grouped.longitude.nunique(dropna=False) == 1))
        coords = grouped[["latitude", "longitude"]].first().loc[stable].sort_index()
        for zone, box in enumerate(BOXES):
            loc = coords[within(coords, box) & ~coords.index.isin(used_ids)].drop_duplicates()
            loc = loc[~pd.MultiIndex.from_frame(loc).isin(list(used_coords))]
            table = rows[rows.station_id.isin(loc.index)].pivot(
                index="time_utc", columns="station_id", values="precipitation")
            n = 0
            for target in loc.index:
                if target in used_ids:
                    continue
                diff = loc[~loc.index.isin(used_ids)] - loc.loc[target]
                dist = np.hypot(diff.latitude, diff.longitude * np.cos(np.radians(loc.loc[target].latitude)))
                nearest = dist[(dist > 0) & (dist < .8)].nsmallest(4)
                if len(nearest) != 4:
                    continue
                values = table[[target, *nearest.index]].dropna().sort_index()
                if len(values) < 260:
                    continue
                observed, base = values.iloc[:, 0], values.iloc[:, 1]
                # Keep the original training eligibility constraint. A dry
                # denominator also makes a 60-day ratio undefined.
                if base.iloc[:60].sum() <= 0 or observed.iloc[:60].equals(base.iloc[:60]):
                    continue
                weights = nearest.to_numpy(dtype=float) ** -2
                key = f"{year}-{zone}-{n}"
                frame = pd.DataFrame(dict(
                    grid_time=values.index, station=key, observed=observed, background=base,
                    idw=values.iloc[:, 1:].to_numpy() @ (weights / weights.sum()),
                    latitude=loc.at[target, "latitude"], longitude=loc.at[target, "longitude"]))
                used_ids.update(values.columns)
                used_coords.update(map(tuple, loc.loc[values.columns].to_numpy()))
                yield key, list(values.columns), frame
                n += 1
                if n == TARGETS:
                    break
            if n != TARGETS:
                raise ValueError(f"Only {n} complete groups for year {year}, zone {zone}")


def prepare(source, work):
    if work.exists() and any(work.iterdir()):
        raise ValueError("Use a new directory to preserve other experiments")
    store = pq.ParquetFile(source)
    excluded = previous_sites(store)
    groups = list(cohorts(store, excluded))
    ids = [s for _, sites, _ in groups for s in sites]
    if len(set(ids)) != len(groups) * 5 or excluded.intersection(ids):
        raise ValueError("Station overlap across cohorts")
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest = dict(source_sha256=digest, prior_excluded=len(excluded), years=YEARS, boxes=BOXES,
                    station_count=len(ids), records=sum(len(f) for _, _, f in groups))
    work.mkdir(parents=True, exist_ok=True)
    for key, _, frame in groups:
        frame.to_csv(work / (key + ".csv"), index=False)
    print(len(groups), "cases", manifest)
    manifest["target_then_donors"] = {key: sites for key, sites, _ in groups}
    (work / "cohort.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    (work / "cases.json").write_text(json.dumps(list(manifest["target_then_donors"])), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.source, args.work)
