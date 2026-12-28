"""Acquire first-hour Texas development data separately from the nine holdout monitors."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd

if __package__:
    from . import air5_compare as a, tx19_series5 as tx
    from .equates_hourly5 import Archive
else:
    import air5_compare as a
    from equates_hourly5 import Archive
    import tx19_series5 as tx


def development(cache, month):
    raw = a.observation_panel(cache, month[:4])
    return raw[raw.start_utc.eq(a.ref.STARTS[month]) & raw.role.eq("development")]


def extract(cache, out, month):
    data = development(cache, month)
    codes = sorted("48"+s[3:].replace("-","") for s in data.site.unique())
    result = Archive(cache / "equates", int(month[:4]), int(month[-2:]))
    body, meta = result.cut(codes)
    meta["sha256"] = hashlib.sha256(body).hexdigest()
    (out / "equates" / f"{month}.csv").write_bytes(body)
    (out / "equates" / f"{month}.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    print(month, len(codes), meta["records"], flush=True)


def registry(cache):
    areas = tx.load(cache/"tx", tx.STATIONS)
    mapping = {}
    for area in areas.values():
        for k, row in area["sites"].items():
            if k == row["modelcode"]:
                mapping.setdefault(row["epacode"], set()).add(k)
    return {k:next(iter(v)) for k,v in mapping.items() if len(v) == 1}


def download(cache, out):
    (out/"equates").mkdir(exist_ok=True,parents=True)
    (out/"tx").mkdir(exist_ok=True)
    names = registry(cache)
    log = tx.load(cache/"tx",tx.RUNS)
    jobs = []
    for month in tx.DATES:
        obs = tx.load(cache/"tx", tx.obs_path(month))
        ids = {"48"+s[3:].replace("-","") for s in development(cache,month).site}
        selected = {k:names[k] for k in sorted(ids.intersection(names)) if k in obs["sites"]}
        jobs.extend(tx.urls(log,month,selected).values())

    def one(path):
        try:
            tx.load(out/"tx",path,True)
        except (KeyError, OSError, ValueError, RuntimeError) as exc:
            print(path.split("/")[-1], type(exc).__name__, flush=True)
    print("CAMx station files",len(jobs),flush=True)
    with ThreadPoolExecutor(5) as network, ThreadPoolExecutor(4) as archive:
        tasks = [archive.submit(extract,cache,out,m) for m in a.ref.STARTS]
        list(network.map(one, jobs))
        for task in tasks:
            task.result()


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache",type=Path)
    cli.add_argument("out",type=Path)
    download(**vars(cli.parse_args()))
