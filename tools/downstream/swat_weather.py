"""Build per-HUC12 precipitation comparisons before opening any discharge labels."""
from pathlib import Path
import argparse
import json
import hashlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

DATES = pd.date_range("2015-01-01", "2019-12-31")
BASINS = {
    "07110005": ("05502300", 5640944, 433),
    "07110006": ("05506350", 5039176, 988),
    "07110008": ("05514500", 2507307, 1479),
}


def gauges(source):
    """Restrict to the MO study area, 07:00 reporter clock. Do not invent UTC bounds."""
    parts = []
    parquet = pq.ParquetFile(source)
    for i in range(parquet.num_row_groups):
        stats = parquet.metadata.row_group(i).column(parquet.schema.names.index("time_utc")).statistics
        if stats and stats.has_min_max and (str(stats.max) < "2015" or str(stats.min) >= "2020"):
            continue
        a = parquet.read_row_group(i).to_pandas()
        valid = (a.latitude.between(37.5, 41.5) & a.longitude.between(-94, -89)
                 & (a.observation_time_local == "0700") & a.precipitation.ge(0)
                 & np.isfinite(a.precipitation) & a.time_utc.between("2015-01-01", "2019-12-31"))
        parts.append(a[valid])
    a = pd.concat(parts, ignore_index=True)
    counts = a.groupby("station_id")
    good = (counts.time_utc.nunique() == counts.size()) & (counts.latitude.nunique() == 1) & (counts.longitude.nunique() == 1)
    return a[a.station_id.isin(good[good].index)].sort_values(["station_id", "time_utc"])


if __name__ == "__main__":
    import sys
    stations = gauges(Path(sys.argv[1]))
    print(len(stations), stations.station_id.nunique())
    stations.to_parquet(sys.argv[2], index=False)
