"""Fetch the previous-day and same-day OISST files used by the WRF project binder."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
from pathlib import Path

from netCDF4 import Dataset, num2date
import requests

if __package__:
    from .wrf_cycle import DAY, PREVIOUS
else:
    from wrf_cycle import DAY, PREVIOUS

SOURCE = ("https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/"
          "v2.1/access/avhrr/")


def fetch(directory, day):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"oisst-avhrr-v02r01.{day}.nc"
    url = SOURCE + day[:6] + "/" + path.name
    if path.exists():
        raw = path.read_bytes()
    else:
        with requests.get(url, timeout=(10, 45), stream=True) as reply:
            reply.raise_for_status()
            raw = reply.raw.read(8_000_001)
    if not 0 < len(raw) <= 8_000_000:
        raise ValueError("unexpected OISST size")
    with Dataset("source", memory=raw) as ds:
        stamp, = num2date(ds["time"][:], ds["time"].units)
        if stamp.strftime("%Y%m%d%H%M%S") != day + "120000":
            raise ValueError("wrong day")
        for key, expected in (("time_coverage_start", "000000"), ("time_coverage_end", "235959")):
            when = datetime.fromisoformat(getattr(ds, key).strip().replace("Z", "+00:00"))
            if when.strftime("%Y%m%d%H%M%S") != day + expected:
                raise ValueError("wrong daily coverage")
        if ds["sst"].units != "Celsius" or ds["sst"].shape != (1, 1, 720, 1440):
            raise ValueError("unexpected OISST layout")
    if not path.exists():
        with path.open("xb") as stream:
            stream.write(raw)
    print(url, len(raw), hashlib.sha256(raw).hexdigest(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weather", type=Path)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    fetch(args.weather, PREVIOUS)
    fetch(args.work, DAY)
