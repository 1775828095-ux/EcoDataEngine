"""Build independent, calendar-balanced GHCN windows without evaluating any algorithm."""
from pathlib import Path
import argparse
import json
import hashlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import prepare_independent_environment as previous


BOXES = ((44.1, -110), (43.1, -91.9), (40, -73.9), (26, -91.9))


def prepare(path, work):
    if work.exists() and any(work.iterdir()):
        raise ValueError("Use an empty experiment directory")
    store = pq.ParquetFile(path)
    excluded = previous.previous_sites(store)
    for year in previous.YEARS:
        for frame in previous.records(store, year, ["station_id", "time_utc", "latitude", "longitude"]):
            for box in previous.BOXES:
                excluded.update(frame.loc[previous.within(frame, box), "station_id"].dropna().unique())
    data = []
    for year in (2018, 2019):
        for frame in previous.records(store, year, None):
            region = np.logical_or.reduce([previous.within(frame, b) for b in BOXES])
            mask = (region & frame.observation_time_local.eq("0700") & frame.station_id.notna()
                    & ~frame.station_id.isin(excluded) & frame.precipitation.ge(0)
                    & np.isfinite(frame.precipitation))
            data.append(frame.loc[mask])
    pool = pd.concat(data, ignore_index=True)
    groups = pool.groupby("station_id")
    stable = ((groups.time_utc.nunique() == groups.size()) & (groups.latitude.nunique() == 1)
              & (groups.longitude.nunique() == 1) & (groups.size() >= 550))
    coords = groups[["latitude", "longitude"]].first().loc[stable].sort_index().drop_duplicates()
    records, used = {}, set()
    for zone, box in enumerate(BOXES):
        loc = coords[previous.within(coords, box)]
        table = pool[pool.station_id.isin(loc.index)].pivot(
            index="time_utc", columns="station_id", values="precipitation").sort_index()
        table.index = pd.to_datetime(table.index)
        for q in (1, 2, 3, 4):
            end = pd.Timestamp(2019, q * 3, 1) + pd.offsets.MonthEnd(0)
            n = 0
            for station in loc.index:
                if station in used:
                    continue
                delta = loc[~loc.index.isin(used)] - loc.loc[station]
                d = np.hypot(delta.latitude, delta.longitude * np.cos(np.radians(loc.at[station, "latitude"])))
                near = d[(d > 0) & (d < .8)].nsmallest(4)
                if len(near) != 4:
                    continue
                v = table.loc[:end, [station, *near.index]].dropna().tail(300)
                if len(v) < 300 or not (v.index[-60:].to_period("Q") == end.to_period("Q")).all():
                    continue
                y, b = v.iloc[:, 0], v.iloc[:, 1]
                if b.iloc[:60].sum() <= 0 or y.iloc[:60].equals(b.iloc[:60]):
                    continue
                w = near.to_numpy() ** -2
                key = f"2019-Q{q}-{zone}-{n}"
                records[key] = pd.DataFrame(dict(grid_time=v.index, station=key, observed=y,
                    background=b, idw=v.iloc[:, 1:].to_numpy() @ (w / w.sum()),
                    latitude=loc.at[station, "latitude"], longitude=loc.at[station, "longitude"]))
                used.update(v.columns)
                n += 1
                if n == 3:
                    break
            print(zone, q, n, flush=True)
    assert used.isdisjoint(excluded) and len(used) == 5 * len(records)
    work.mkdir(parents=True, exist_ok=True)
    for key, frame in records.items():
        frame.to_csv(work / (key + ".csv"), index=False)
    (work / "cases.json").write_text(json.dumps(list(records)), encoding="utf8")
    with path.open("rb") as stream:
        manifest = dict(excluded=len(excluded), targets=len(records), unique_stations=len(used),
                        source_sha256=hashlib.file_digest(stream, "sha256").hexdigest())
    (work / "manifest.json").write_text(json.dumps(manifest), encoding="utf8")
    print(manifest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", required=True, type=Path)
    cli.add_argument("--work", required=True, type=Path)
    args = cli.parse_args()
    prepare(args.source, args.work)
