"""Frozen downstream protocol for sub-basin gauges in the NAM model."""
import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd

from swat_native import prepare, rows, launch, digest
from swat_weather import BASINS

YEAR = 2019
ARMS = ("single", "fixed", "uniform", "candidate", "delivered")


def request_channels(root, bindings):
    """Request the same daily outputs in every arm before any gauge is scored."""
    obj = root / "object.prt"
    recs = rows(obj)[2:]
    channels = rows(root/"cha.key")[2:]
    for site, comid, channel in sorted(set(map(tuple, bindings))):
        if [r[0] for r in channels if int(r[2]) == comid] != [str(channel)]:
            raise ValueError(f"Reach mismatch for {site}")
        outputs = [r[4] for r in recs if r[1:4] == ["sdc", str(channel), "tot"]]
        name = f"comid_{comid}.out"
        if not outputs:
            if any(r[4] == name for r in recs):
                raise ValueError("Requested file already bound to a different reach")
            line = f"{len(recs)+1:12d}      sdc{channel:12d}      tot       {name}\r\n"
            with obj.open("ab") as f:
                f.write(line.encode())
            recs.append(line.split())
        elif name not in outputs and outputs != ["fish_" + name]:
            raise ValueError("Unexpected reach output")


def configure(root, huc, binding=None, *, extra_outputs=(), year=YEAR):
    first = year - 3
    site, comid, channel = BASINS[huc] if binding is None else binding
    reach, = [r for r in rows(root/"cha.key")[2:] if int(r[2]) == comid]
    if int(reach[0]) != channel or any(r[1].startswith("in_") for r in rows(root/"recall.rec")[2:]):
        raise ValueError("Reach or upstream input mismatch")
    atmo = rows(root/"atmo.cli")[2]
    if atmo[1] != "yr" or int(atmo[3]) + int(atmo[4]) <= year:
        raise ValueError("Annual atmospheric input coverage")
    for item in rows(root/"recall.rec")[2:]:
        data = rows(root / item[3])[3:]
        if item[2] != "3" or not set(range(first, year+1)) <= {int(r[3]) for r in data}:
            raise ValueError("Point-source coverage")
    timefile = root / "time.sim"
    if rows(timefile)[-1] != ["0","2000","0","2018","0"]:
        raise ValueError("Unexpected model period")
    timefile.write_bytes(timefile.read_bytes().replace(b"2000", str(first).encode()).replace(b"2018", str(year).encode()))
    request_channels(root, [(site, comid, channel), *extra_outputs])
    station = {r[0]: r[2] for r in rows(root/"weather-sta.cli")[2:]}
    if set(station.values()) != {r[0] for r in rows(root/"pcp.cli")[2:]}:
        raise ValueError("Precipitation catalogue mismatch")
    for suffix in ("pcp", "tmp"):
        for r in rows(root/f"{suffix}.cli")[2:]:
            table = rows(root/r[0])
            if table[2][1] != "0" or int(table[3][0]) > first or int(table[-1][0]) <= year:
                raise ValueError("Expected daily forcing through the evaluation year")
    return station


def change_rain(path, series, *, year=YEAR):
    """Write only the simulation year and preserve all original metadata and other dates."""
    dates = pd.date_range(f"{year}-01-01", f"{year}-12-31")
    if not series.index.equals(dates) or not np.isfinite(series).all() or (series < 0).any():
        raise ValueError("Need one full calendar year of finite nonnegative target values")
    data = path.read_bytes().splitlines(keepends=True)
    read = []
    for i in range(3, len(data)):
        yr, day, value = data[i].split()
        if int(yr) != year:
            continue
        if int(day) != len(read)+1:
            raise ValueError("Nonconsecutive project day")
        new = round(float(series.iloc[len(read)]), 2)
        if new != float(value):
            data[i] = yr + b"\t" + day + f"\t {new:.2f}\r\n".encode()
        read.append(new)
    if len(read) != len(series):
        raise ValueError("Incomplete weather input")
    path.write_bytes(b"".join(data))
    np.testing.assert_array_equal([float(r[2]) for r in rows(path)[3:] if r[0] == str(year)], read)


def run(work, huc, arm, *, binding=None, extra_outputs=(), timeout=1800, year=YEAR):
    project = work / "basins" / (huc + ".zip")
    where = work / "swat" / huc
    root = where / arm
    engine = prepare(project, root)
    station = configure(root, huc, binding, extra_outputs=extra_outputs, year=year)
    if arm != "single":
        frozen = where/"policy"
        plan = json.loads((frozen/"decisions.json").read_text(encoding="utf8"))
        if set(plan) != set(station):
            raise ValueError("Incomplete routing")
        for key, name in station.items():
            inputs = frozen/(key+".csv")
            if digest(inputs) != plan[key]["sha256"] or digest(root/name) != plan[key]["source_sha256"]:
                raise ValueError("Frozen weather or original data changed")
            series = pd.read_csv(inputs, index_col="date", parse_dates=["date"])
            if not plan[key]["accepted"] and not np.array_equal(series.single, series.delivered):
                raise ValueError("Rejected candidate written to default")
            change_rain(root/name, series[arm], year=year)
        prior = json.loads((where/"single.json").read_text(encoding="utf8"))
        if not prior["success"]:
            raise ValueError("Single-source baseline required")
        manifest = {k: digest(root/k) for k in prior["inputs"]}
        changes = {k for k, v in manifest.items() if prior["inputs"][k] != v}
        if not changes <= set(station.values()):
            raise ValueError("Non-rain input changed")
        # Identical input reuses a verified run only. Keep an explicit manifest for the reuse.
        for key in ARMS[:ARMS.index(arm)]:
            trace = where/(key+".json")
            if trace.exists():
                meta = json.loads(trace.read_text(encoding="utf8"))
                if meta["success"] and meta["inputs"] == manifest and not meta.get("reused"):
                    reused = dict(arm=arm, huc=huc, reused=key, inputs=manifest,
                                  success=True, command=None, exit=None)
                    (where/(arm+".json")).write_text(json.dumps(reused,indent=2),encoding="utf8")
                    print(huc, arm, "identical to", key)
                    return
    record = launch(engine, arm, project, timeout=timeout)
    print(huc, arm, record["seconds"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("huc", choices=BASINS)
    parser.add_argument("arm", choices=ARMS)
    args = parser.parse_args()
    run(args.work, args.huc, args.arm)
