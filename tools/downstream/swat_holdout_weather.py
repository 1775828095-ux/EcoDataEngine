"""Prepare held-out SWAT+ gauge archives without screening stations on future observations."""
from argparse import ArgumentParser
from pathlib import Path
import json

import pandas as pd
import numpy as np
import pyarrow.parquet as pq

from swat_native import digest
from swat_weather import BOUNDS


def extract(source, first, last):
    records = pq.ParquetFile(source)
    parts = []
    for i in range(records.num_row_groups):
        stats = records.metadata.row_group(i).column(records.schema.names.index("time_utc")).statistics
        if stats and stats.has_min_max and (str(stats.max) < str(first) or str(stats.min) >= str(last+1)):
            continue
        a = records.read_row_group(i).to_pandas()
        south, north, west, east = BOUNDS["expand"]
        valid = (a.latitude.between(south, north) & a.longitude.between(west, east)
                 & (a.observation_time_local == "0700") & a.precipitation.ge(0)
                 & np.isfinite(a.precipitation) & a.time_utc.between(f"{first}-01-01", f"{last}-12-31"))
        parts.append(a[valid])
    return pd.concat(parts, ignore_index=True)


def hold_locations(records, prior):
    """Development-only quality check. Later station moves or duplicates are missing days."""
    counts = prior.groupby("station_id")
    valid = ((counts.time_utc.nunique() == counts.size()) & (counts.latitude.nunique() == 1)
             & (counts.longitude.nunique() == 1))
    sites = prior.loc[prior.station_id.isin(valid[valid].index),
                      ["station_id","latitude","longitude"]].drop_duplicates()
    days = records[~records.duplicated(["station_id","time_utc"], keep=False)]
    return days.merge(sites, validate="many_to_one").sort_values(["station_id","time_utc"])


def prepare(source, archive, out):
    out.mkdir(parents=True, exist_ok=True)
    expected = "97aee17e2d0008bc93f3b36a959c3f5298db8430fda2032cefe3782e164b1bce"
    if digest(source) != expected:
        raise ValueError("Unknown gauge archive")
    data = extract(source, 2010, 2014)
    future = extract(source, 2020, 2020)
    manifest = dict(source=expected, years=[2010,2011,2012,2013,2014,2020], outputs={})
    for region, (south, north, west, east) in BOUNDS.items():
        sample = data[data.latitude.between(south,north) & data.longitude.between(west,east)]
        train = sample.loc[sample.time_utc < "2013"]
        locked = hold_locations(sample, train)
        # The transfer keeps the original donor identities, station positions and weights.
        old = pd.read_parquet(archive/(region+".parquet"))
        for year, rows in [(2014,locked),(2020,hold_locations(future, old))]:
            p = out/f"{region}_{year}.parquet"
            rows.to_parquet(p, index=False)
            manifest["outputs"][p.name] = dict(sha256=digest(p), rows=len(rows), stations=rows.station_id.nunique())
            print(p.name, manifest["outputs"][p.name], flush=True)
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("source","archive","out"):
        p.add_argument(key,type=Path)
    prepare(**vars(p.parse_args()))
