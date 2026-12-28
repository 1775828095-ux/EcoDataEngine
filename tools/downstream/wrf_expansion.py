"""W23 predeclared third cohort. Read no weather verification labels during screening."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone, timedelta
from pathlib import Path
import hashlib
import json
import shutil

DOC = Path(__file__).resolve().parents[2]/"docs/validation/downstream/wrf"
PROTOCOL = DOC/"expand_protocol.md"
DAYS = tuple(PROTOCOL.read_text("utf8").split("```text\n")[1].split("\n```")[0].split())
TARGET = 24
ORIGINS = DOC/"expand_origins.json"
PROTOCOL_HASH = "c627c2ca25ebe14ea14c428933fc80e07f829a31eadf6f8a0cba3917a894d246"
ORIGIN_HASH = "ed6b605485290c8e6f7b2d812e2c0ecd09fe5b03d530e4006697018409839a51"


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def eligible():
    if digest(PROTOCOL) != PROTOCOL_HASH or digest(ORIGINS) != ORIGIN_HASH:
        raise ValueError("expansion protocol or pinned origins changed")
    cases = json.loads(ORIGINS.read_text("utf8"))
    if tuple(cases) != DAYS:
        raise ValueError("unexpected candidate order")
    return tuple(d for d, v in cases.items() if v["status"] == "ACCEPTED")


def screen(root, out):
    if __package__:
        from . import wrf_sst_history as history
    else:
        import wrf_sst_history as history
    from netCDF4 import Dataset

    from concurrent.futures import ThreadPoolExecutor
    from urllib3.exceptions import HTTPError

    results = {}
    if len(DAYS) != 40 or len(set(DAYS)) != 40 or out.exists():
        raise ValueError("unexpected protocol or occupied screen destination")
    if shutil.disk_usage(root).free < 16*1024**3:
        raise RuntimeError("reserve 16 GiB free")
    def get(day):
        try:
            history.daily(root/"sst", datetime.strptime(day,"%Y%m%d"))
        except (ValueError, KeyError, OSError, history.requests.RequestException, HTTPError) as exc:
            return str(exc)[:190]
        return None

    # NetCDF reads remain serial and offline. Only network transfers use the pool.
    with ThreadPoolExecutor(max_workers=3) as pool:
        attempted = dict(zip(DAYS, pool.map(get, DAYS)))
    for day in DAYS:
        when = datetime.strptime(day,"%Y%m%d").replace(tzinfo=timezone.utc)
        stamp = when - timedelta(days=history.asof.LAG_DAYS)
        path = root/"sst"/f"oisst-avhrr-v02r01.{stamp:%Y%m%d}.nc"
        url = history.asof.SOURCE + stamp.strftime("%Y%m/") + path.name
        case = dict(status="UNAVAILABLE", source=url)
        try:
            if not path.exists():
                raise OSError(attempted[day] or "missing OISST download")
            try:
                meta = history.obtain(path, url, when)
            except ValueError as exc:
                if not str(exc).startswith("source timestamp not prior to issue:"):
                    raise
                meta = json.loads(path.with_suffix(".nc.json").read_text("utf8"))
            if (meta["url"] != url or meta["sha256"] != digest(path)
                    or meta["bytes"] != path.stat().st_size):
                raise ValueError("unmatched OISST receipt")
            case.update({k:meta[k] for k in ("sha256","bytes","server_last_modified")})
            case["status"] = "FAILED_OISST_VINTAGE"
            with Dataset(path) as ds:
                dates = history.asof.check_times({k:getattr(ds,k,None) for k in history.asof.TIMES},when)
                if ds["ice"].dimensions != ds["sst"].dimensions:
                    raise ValueError("different ice grid")
            if not datetime.fromisoformat(dates["date_modified"]) <= datetime.fromisoformat(meta["server_last_modified"]) < when:
                raise ValueError("source revision outside cycle")
            case.update(status="ACCEPTED", dates=dates)
        except (ValueError, KeyError, OSError, history.requests.RequestException, HTTPError) as exc:
            case["reason"] = str(exc)[:190]
        results[day] = case
        print(day, case["status"], case.get("reason",""),flush=True)
        (root/"screen-progress.json").write_text(json.dumps(results,indent=2),encoding="utf8")
    with out.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(results,stream,indent=2)
        stream.write("\n")
    print("accepted", sum(v["status"]=="ACCEPTED" for v in results.values()), digest(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    screen(**vars(parser.parse_args()))
