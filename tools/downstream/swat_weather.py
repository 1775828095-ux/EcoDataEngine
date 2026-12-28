"""Build per-HUC12 precipitation comparisons before opening any discharge labels."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

DATES = pd.date_range("2015-01-01", "2019-12-31")
MISSOURI = {
    "07110005": ("05502300", 5640944, 433),
    "07110006": ("05506350", 5039176, 988),
    "07110008": ("05514500", 2507307, 1479),
}


MINNESOTA = {
    "07010207": ("05286000", 2367166, 927),
    "07020002": ("05294000", 4104611, 474),
    "07020003": ("05300000", 4113256, 979),
}
COHORTS = {"mo": MISSOURI, "mn": MINNESOTA}
BASINS = {**MISSOURI, **MINNESOTA}


def region_for(huc):
    region, = [key for key, cases in COHORTS.items() if huc in cases]
    return region


BOUNDS = {"mo": (37.5, 41.5, -94., -89.), "mn": (43., 49.5, -98.5, -91.),
          "expand": (35., 51., -99., -85.)}


def gauges(source, region="mo"):
    """Use a fixed bounding box and 07:00 reporter clock. Do not invent UTC bounds."""
    south, north, west, east = BOUNDS[region]
    parts = []
    parquet = pq.ParquetFile(source)
    for i in range(parquet.num_row_groups):
        stats = parquet.metadata.row_group(i).column(parquet.schema.names.index("time_utc")).statistics
        if stats and stats.has_min_max and (str(stats.max) < "2015" or str(stats.min) >= "2020"):
            continue
        a = parquet.read_row_group(i).to_pandas()
        valid = (a.latitude.between(south, north) & a.longitude.between(west, east)
                 & (a.observation_time_local == "0700") & a.precipitation.ge(0)
                 & np.isfinite(a.precipitation) & a.time_utc.between("2015-01-01", "2019-12-31"))
        parts.append(a[valid])
    a = pd.concat(parts, ignore_index=True)
    counts = a.groupby("station_id")
    good = (counts.time_utc.nunique() == counts.size()) & (counts.latitude.nunique() == 1) & (counts.longitude.nunique() == 1)
    return a[a.station_id.isin(good[good].index)].sort_values(["station_id", "time_utc"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--region", choices=BOUNDS, default="mo")
    args = parser.parse_args()
    stations = gauges(args.source, args.region)
    print(len(stations), stations.station_id.nunique())
    stations.to_parquet(args.destination, index=False)
