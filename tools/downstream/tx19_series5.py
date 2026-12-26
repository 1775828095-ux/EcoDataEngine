"""Download the public TCEQ Release 3 hourly series for the frozen TX19 roster."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import requests

if __package__:
    from .equates_hourly5 import targets
else:
    from equates_hourly5 import targets

ROOT="https://www.tceq.texas.gov/assets/public/implementation/air/am/modeling/txo3/mpe"
DATES=("201905","201907","201909")
STATIONS = "/js/siteByArea.2019.txs_4km.json"
RUNS = "/js/amda_runLog.json"


def load(cache, path, fetch=False):
    out=cache / path.split("/")[-1]
    if fetch and not out.exists():
        for i in range(3):
            try:
                r=requests.get(ROOT+path,timeout=(10,50))
                r.raise_for_status()
                json.loads(r.content)
                out.write_bytes(r.content)
                break
            except requests.RequestException:
                if i==2: raise
                time.sleep(2)
    return json.loads(out.read_bytes())


def names(cache, fetch=False):
    registry=load(cache, STATIONS, fetch)
    held=set(targets())
    entries={}
    for area in registry.values():
        for name, site in area["sites"].items():
            if site["epacode"] in held:
                if entries.setdefault(site["epacode"], name)!=name or name!=site["modelcode"]:
                    raise ValueError("Ambiguous CAMS code")
    if set(entries)!=held or len(set(entries.values()))!=len(held):
        raise ValueError("Incomplete TCEQ station mapping")
    return entries


def urls(log, month, codes):
    run, = [r["runs"] for k,r in log.items() if k.startswith(month+"01-")]
    version, = [v for k,v in run.items() if k.endswith(".release3")]
    if not version.startswith("camx720_cb6r5.txo3.bc19_"):
        raise ValueError("Unexpected CAMx baseline")
    folder=".".join(version.split(".")[2:])
    return {s:f"/data/{folder}/Time_Series/cams/ts.{version}.txs_4km.1h.cams.{name}.json"
            for s,name in codes.items()}


def obs_path(month):
    return f"/data/obs/aq.data.cams.tx.{month}.1h.json"


def download(cache):
    cache.mkdir(parents=True,exist_ok=True)
    runs=load(cache,RUNS,True)
    codes=names(cache,True)
    paths=[obs_path(m) for m in DATES]
    for m in DATES: paths.extend(urls(runs,m,codes).values())
    with ThreadPoolExecutor(max_workers=5) as pool:
        for path in pool.map(lambda p: (load(cache,p,True),p)[1], paths):
            print(path.split("/")[-1],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache",type=Path)
    download(p.parse_args().cache)
