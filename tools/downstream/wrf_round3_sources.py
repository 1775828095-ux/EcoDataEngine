"""Collect 2024 WRF inputs and held-out labels separately. No verification scores in screening."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import shutil

if __package__:
    from . import wrf_expansion as old, wrf_archive as archive, wrf_sst_history as history
else:
    import wrf_expansion as old, wrf_archive as archive, wrf_sst_history as history

DOC = old.DOC.parent / "followup/wrf3"
PROTOCOL = DOC/"protocol.md"
PROTOCOL_HASH = "eb1c5669797d0239933b09b420a0446b5f411ec600872462ddbe801979a43b42"
DAYS = tuple(f"2024{m:02}17" for m in (1,4,7,10,2,5,8,11,3,6,9,12))
EXTRA = ("USW00013881", "USW00013722", "USW00013883", "USW00013740", "USW00013874", "USW00003813")
GHCN = "https://noaa-ghcnh-pds.s3.us-east-1.amazonaws.com/hourly/access/by-year/2024/psv/"
NDBC = history.NDBC.replace("h2022.nc", "h2024.nc")


def protocol():
    days = PROTOCOL.read_text("utf8").split("```text\n")[1].split("\n```")[0].split()
    if tuple(days) != DAYS or old.digest(PROTOCOL) != PROTOCOL_HASH:
        raise ValueError("unexpected 2024 protocol")
    if set(EXTRA).intersection(archive.SITES) or len(history.SITES) != 45:
        raise ValueError("unexpected station lists")
    return days


def save(path, obj):
    with path.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
        stream.write("\n")


def screen(root):
    from netCDF4 import Dataset
    from urllib3.exceptions import HTTPError
    from requests.exceptions import RequestException
    errors = (KeyError, OSError, ValueError, HTTPError, RequestException)

    def get(day):
        stamp = datetime.strptime(day, "%Y%m%d").replace(tzinfo=timezone.utc)
        date = stamp - timedelta(days=history.asof.LAG_DAYS)
        path = root/"sst"/f"oisst-avhrr-v02r01.{date:%Y%m%d}.nc"
        url = history.asof.SOURCE + date.strftime("%Y%m/") + path.name
        item = dict(status="UNAVAILABLE", source=url)
        try:
            try:
                meta = history.obtain(path, url, stamp)
            except ValueError as exc:
                if not str(exc).startswith("source timestamp not prior to issue:"):
                    raise
                meta = json.loads(path.with_suffix(".nc.json").read_text("utf8"))
            if (meta["url"] != url or meta["sha256"] != old.digest(path)
                    or meta["bytes"] != path.stat().st_size):
                raise ValueError("unmatched OISST receipt")
            item.update({k:meta[k] for k in ("sha256","bytes","server_last_modified")})
        except errors as exc:
            item["reason"] = str(exc)[:190]
        return stamp, path, item

    results = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for day, (when, path, case) in zip(DAYS, pool.map(get, DAYS), strict=True):
            if "reason" not in case:
                case["status"] = "FAILED_OISST_VINTAGE"
                try:
                    with Dataset(path) as ds:
                        dates = history.asof.check_times({k:getattr(ds,k,None) for k in history.asof.TIMES},when)
                        if ds["ice"].dimensions != ds["sst"].dimensions:
                            raise ValueError("different ice grid")
                    if not datetime.fromisoformat(dates["date_modified"]) <= datetime.fromisoformat(case["server_last_modified"]) < when:
                        raise ValueError("source revision outside cycle")
                    case.update(status="ACCEPTED", dates=dates)
                except errors as exc:
                    case["reason"] = str(exc)[:190]
            results[day] = case
            print(day, case["status"], case.get("reason",""), flush=True)
    save(root/"origins.json", results)


def labels(root):
    from urllib3.exceptions import HTTPError
    from requests.exceptions import RequestException
    def get(site):
        is_weather = site.startswith("USW")
        path = (root/f"GHCNh_{site}_2024.psv" if is_weather else root/"verification"/(site+".nc"))
        url = GHCN+path.name if is_weather else NDBC.format(site, site)
        try:
            receipt = history.obtain(path, url, datetime.now(timezone.utc),
                                     limit=32_000_000 if is_weather else 8_000_000)
            result = dict(key=site, status="AVAILABLE", source=receipt)
        except (KeyError, OSError, ValueError, HTTPError, RequestException) as exc:
            result = dict(key=site, status="NOT_AVAILABLE", url=url, reason=str(exc)[:220])
        print(site, result["status"], result.get("reason", ""), flush=True)
        return result

    with ThreadPoolExecutor(max_workers=3) as pool:
        weather = list(pool.map(get, (*archive.SITES, *EXTRA)))
        water = list(pool.map(get, history.SITES))
    save(root/"weather.json", weather)
    save(root/"verification/inventory.json", water)
    if any(r["status"] != "AVAILABLE" for r in weather[:len(archive.SITES)]):
        raise RuntimeError("missing primary station archive")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("screen","labels"))
    parser.add_argument("root", type=Path)
    options = parser.parse_args()
    protocol()
    if shutil.disk_usage(options.root).free < 32 * 1024**3:
        raise RuntimeError("reserve 32 GiB free")
    {"screen": screen, "labels": labels}[options.command](options.root.resolve(strict=True))
