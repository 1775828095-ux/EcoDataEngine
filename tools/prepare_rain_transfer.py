"""Prepare separate GHCN sites and seasons. Never inspect any trial score.

Only the script belongs in Git. The case labels, station key and daily observations
are for a private, otherwise empty experiment directory.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import prepare_independent_environment as previous
import prepare_quarter_review as quarterly


PRIOR = ((previous.PRIOR_YEARS, previous.PRIOR_BOXES),
         (previous.YEARS, previous.BOXES), ((2018, 2019), quarterly.BOXES))
# South, north, west, east. Remove all previous footprints within these windows.
REGIONS = ((28, 38, -116, -108), (28, 38, -108, -100),
           (34, 42, -100, -92), (34, 42, -87, -79))
YEARS = (2015, 2016)

# Third seasonal cohort. Freeze before any method evaluation. The old 2015-16
# regions join the exclusion mask, including unselected and auxiliary stations.
BLIND_YEARS = (2013, 2014)
BLIND_REGIONS = ((30, 44, -126, -117), (38, 50, -117, -100),
                 (30, 50, -100, -89), (30, 50, -89, -72))


def in_region(df, region):
    south, north, west, east = region
    return (df.latitude.between(south, north, inclusive="left")
            & df.longitude.between(west, east, inclusive="left"))


def footprint(df, boxes):
    return np.logical_or.reduce([previous.within(df, box) if len(box) == 2 else in_region(df, box)
                                 for box in boxes])


def prior_ids(store, prior=PRIOR):
    """Exclude even unselected IDs in the full area and year of each previous cohort."""
    fields = ["time_utc", "station_id", "latitude", "longitude"]
    ids = set()
    for years, boxes in prior:
        for year in years:
            for frame in previous.records(store, year, fields):
                loc = frame[fields[1:]].drop_duplicates()
                ids.update(loc.loc[footprint(loc, boxes), "station_id"].dropna().unique())
    return ids


def sites(store, excluded, boxes, *, years=YEARS):
    # Track all eligible morning observations before restricting to new regions.
    pool, invalid = [], set()
    for year in years:
        for frame in previous.records(store, year, None):
            keep = (frame.observation_time_local.eq("0700") & frame.station_id.notna()
                    & ~frame.station_id.isin(excluded) & frame.precipitation.ge(0)
                    & np.isfinite(frame.precipitation))
            candidates = frame.loc[keep]
            invalid.update(candidates.loc[footprint(candidates, boxes), "station_id"].unique())
            pool.append(candidates)
    data = pd.concat(pool, ignore_index=True)
    groups = data.groupby("station_id")
    stable = ((groups.size() >= 550) & (groups.time_utc.nunique() == groups.size())
              & (groups.latitude.nunique(dropna=False) == 1)
              & (groups.longitude.nunique(dropna=False) == 1))
    coords = groups[["latitude", "longitude"]].first().loc[stable].dropna().sort_index()
    return data, coords[~coords.index.isin(invalid)].drop_duplicates()


def panels(data, coords, *, years=YEARS, regions=REGIONS):
    used = set()
    for zone, box in enumerate(regions):
        loc = coords[in_region(coords, box)]
        table = data[data.station_id.isin(loc.index)].pivot(
            index="time_utc", columns="station_id", values="precipitation").sort_index()
        table.index = pd.to_datetime(table.index)
        for quarter in range(1, 5):
            end = pd.Timestamp(years[-1], 3*quarter, 1) + pd.offsets.MonthEnd(0)
            count = 0
            for target in loc.index:
                if target in used:
                    continue
                delta = loc[~loc.index.isin(used)] - loc.loc[target]
                distance = np.hypot(delta.latitude,
                                    delta.longitude * np.cos(np.radians(loc.at[target, "latitude"])))
                near = distance[(distance > 0) & (distance < .8)].nsmallest(4)
                if len(near) != 4:
                    continue
                series = table.loc[:end, [target, *near.index]].dropna().tail(300)
                if len(series) != 300 or not (series.index[-60:].to_period("Q") == end.to_period("Q")).all():
                    continue
                # Same fit-only eligibility check as the 2019 study.
                train = series.iloc[:60]
                if train.iloc[:, 1].sum() <= 0 or train.iloc[:, 0].equals(train.iloc[:, 1]):
                    continue
                weights = near.to_numpy() ** -2
                name = f"{years[-1]}-Q{quarter}-{zone}-{count}"
                used.update(series.columns)
                yield name, series, weights / weights.sum()
                count += 1
                if count == 3:
                    break
            if count != 3:
                raise ValueError(f"Only {count} eligible sites for region {zone}, Q{quarter}")


def prepare(path, work, *, blind=False):
    if work.exists() and any(work.iterdir()):
        raise ValueError("Use an empty private output directory")
    store = pq.ParquetFile(path)
    if store.schema_arrow.field("precipitation").metadata.get(b"units") != b"mm":
        raise ValueError("Expected precipitation amounts in mm")
    prior = PRIOR + ((YEARS, REGIONS),) if blind else PRIOR
    years, regions = (BLIND_YEARS, BLIND_REGIONS) if blind else (YEARS, REGIONS)
    boxes = tuple(b for _, area in prior for b in area)
    excluded = prior_ids(store, prior)
    data, coords = sites(store, excluded, boxes, years=years)
    batches = list(panels(data, coords, years=years, regions=regions))
    ids = [site for _, frame, _ in batches for site in frame.columns]
    overlap = len(set(ids).intersection(excluded))
    repeated = len(ids) - len(set(ids))
    inside = int(footprint(coords.loc[ids], boxes).sum())
    duplicates = int(coords.loc[ids].duplicated().sum())
    if len(batches) != 48 or len(ids) != 240 or overlap or repeated or inside or duplicates:
        raise ValueError("Invalid size or station/coordinate overlap")
    # NOAA PRCP encoding granularity, not a measured instrument uncertainty.
    raw = np.concatenate([v.to_numpy().ravel() for _, v, _ in batches])
    rounded = (np.rint(raw.astype(float) * 10) / 10).astype(raw.dtype)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest = dict(source_sha256=digest, years=years, regions=regions, excluded=len(excluded),
                    prior_id_overlap=overlap, within_prior_boxes=inside, repeated_ids=repeated,
                    duplicate_coordinates=duplicates, targets=len(batches), unique_stations=len(set(ids)),
                    quarter_counts=Counter(k.split("-")[1] for k, _, _ in batches),
                    matched_days=sum(len(v) for _, v, _ in batches), reserved_days=60*len(batches),
                    raw_values=int(raw.size), raw_dtype=str(raw.dtype),
                    off_tenth_mm=int(np.count_nonzero(rounded != raw)))
    if blind:
        if any(set(years).intersection(old_years) for old_years, _ in prior):
            raise ValueError("Blind years must not overlap any earlier cohort")
        if any(not frame.index.is_unique or not frame.index.is_monotonic_increasing
               or not set(frame.index.year).issubset(years) for _, frame, _ in batches):
            raise ValueError("Require distinct chronological daily matches from the reserved years")
        manifest.update(cohort="blind", excluded_years=sorted(y for yrs, _ in prior for y in yrs),
                        excluded_boxes=boxes, candidate_sites_outside_prior=len(coords))
    work.mkdir(parents=True, exist_ok=True)
    crosswalk = {}
    for name, frame, weights in batches:
        station = frame.columns[0]
        sample = pd.DataFrame(dict(grid_time=frame.index, station=name, observed=frame.iloc[:, 0],
                                   background=frame.iloc[:, 1], idw=frame.iloc[:, 1:].to_numpy() @ weights,
                                   latitude=coords.at[station, "latitude"], longitude=coords.at[station, "longitude"]))
        sample.to_csv(work / (name + ".csv"), index=False)
        crosswalk[name] = list(frame.columns)
    for name, output in (("manifest", manifest), ("target_then_donors", crosswalk), ("cases", list(crosswalk))):
        (work / (name + ".json")).write_text(json.dumps(output, indent=2) + "\n", encoding="utf8")
    print(manifest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", required=True, type=Path)
    cli.add_argument("--work", required=True, type=Path)
    cli.add_argument("--blind", action="store_true",
                     help="Use the 2013-14 cohort excluding all earlier study areas and station IDs")
    args = cli.parse_args()
    prepare(args.source, args.work, blind=args.blind)
