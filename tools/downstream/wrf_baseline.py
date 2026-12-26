"""Read back the W23 development baseline and pair the +3 h frame with GHCNh."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import tarfile

from netCDF4 import Dataset, chartostring
import numpy as np

if __package__:
    from . import wrf_archive as wrf
    from .wrf_cycle import START, END, PREVIOUS, LABEL
else:
    import wrf_archive as wrf
    from wrf_cycle import START, END, PREVIOUS, LABEL

MET = tuple(f"met_em.d01.{t:%Y-%m-%d_%H:%M:%S}.nc" for t in (START, END))
HISTORY = f"wrfout_d01_{START:%Y-%m-%d_%H:%M:%S}"
STAGES = ("geogrid", "ungrib", "metgrid", "real", "wrf")


def files(source, arm=""):
    names = {"geo_em.d01.nc", "wrfinput_d01", "wrfbdy_d01", "wrflowinp_d01", HISTORY, *MET,
             "exits.txt", "namelist.input", "namelist.wps", "namelist.output"}
    aliases = {key.replace(":", "_"): key for key in (*MET, HISTORY)}
    data = {}

    def wanted(name):
        return name in aliases or name in names or name.endswith((".log", ".console"))

    def add(name, size, read):
        key = aliases.get(name, name)
        if key in data or size > 100 * 1024**2:
            raise ValueError("duplicate or oversized development artifact")
        data[key] = read()

    if source.is_dir():
        for path in (source/arm).iterdir():
            if wanted(path.name) and path.is_file():
                add(path.name, path.stat().st_size, path.read_bytes)
        return data
    with tarfile.open(source, "r|*") as store:
        for f in store:
            prefix = arm + "/" if arm else ""
            if f.isfile() and f.name.startswith(prefix):
                name = f.name[len(prefix):]
                if "/" not in name and wanted(name):
                    add(name, f.size, store.extractfile(f).read)
    return data


def settings(raw):
    text = raw.decode("ascii")
    result = {}
    for opt in ("SST_UPDATE", "SST_SKIN"):
        found, = re.findall(rf"(?im)^\s*{opt}\s*=\s*([01])\s*,", text)
        result[opt] = int(found)
    return result


def check_stages(data, stages):
    expected = [f"{stage}.exe 0" for stage in stages]
    if data["exits.txt"].decode().splitlines() != expected:
        raise ValueError("missing or unsuccessful stage")
    for stage in stages:
        marker = {"real": b"SUCCESS COMPLETE REAL_EM INIT", "wrf": b"SUCCESS COMPLETE WRF"}.get(
            stage, b"Successful completion")
        if not any(marker in contents for name, contents in data.items()
                   if name.startswith(stage + ".") and name.endswith((".console", ".log"))):
            raise ValueError("missing completion marker for " + stage)


def read_run(data):
    check_stages(data, STAGES)
    required = ("geo_em.d01.nc", "wrfbdy_d01", "namelist.input", "namelist.wps")
    if not all(data.get(key) for key in required):
        raise ValueError("incomplete configuration or boundary files")
    for key in ("geo_em.d01.nc", "wrfbdy_d01"):
        with Dataset("case", memory=data[key]) as ds:
            if len(ds.dimensions["west_east"]) != 60 or len(ds.dimensions["south_north"]) != 60:
                raise ValueError("unexpected W23 dimensions")
    return read_fields(data, (*MET, "wrfinput_d01", HISTORY))


def read_fields(data, names):
    frames = []
    for name in names:
        with Dataset("case", memory=data[name]) as ds:
            times = [datetime.fromisoformat(str(t)) for t in chartostring(ds["Times"][:])]
            expected = [START, END] if name == HISTORY else [END if name == MET[1] else START]
            if times != expected:
                raise ValueError("unexpected timestamps for " + name)
            for i, when in enumerate(times):
                field = {"title": getattr(ds, "TITLE", "").strip(), "time": when}
                for key in ("LANDMASK", "SEAICE", "XLAT", "XLONG"):
                    v = key + "_M" if key in ("XLAT", "XLONG") and name in MET else key
                    field[key] = wrf.numeric(ds[v], i)
                if name in MET:
                    field["FLAG_SST"] = getattr(ds, "FLAG_SST", None)
                    field["LU_INDEX"] = wrf.numeric(ds["LU_INDEX"], i)
                else:
                    field["LAKEMASK"] = wrf.numeric(ds["LAKEMASK"], i)
                for var in (("SKINTEMP", "SST") if name in MET else ("SST", "TSK", "T2", "U10", "V10")):
                    if var == "SST" and name in MET and var not in ds.variables:
                        continue
                    unit = "m s-1" if var in ("U10", "V10") else "K"
                    if ds[var].units.strip() != unit:
                        raise ValueError(f"unexpected {var} units")
                    field[var] = wrf.numeric(ds[var], i)
                    if name not in MET and not np.isfinite(field[var]).all():
                        raise ValueError("nonfinite model field")
                if name not in MET:
                    field["dx"] = float(ds.DX)
                    if field["dx"] != 30000 or datetime.fromisoformat(ds.START_DATE) != START:
                        raise ValueError("unexpected WRF grid spacing or initialization")
                if not np.isin(field["LANDMASK"], [0, 1]).all():
                    raise ValueError("invalid land mask")
                if frames:
                    wrf.check_grid(frames[0], field)
                frames.append(field)
    return frames


def site_observations(weather):
    """Snapshot the quality-filtered assessment rows once for all arms."""
    return {station: wrf.observations(weather/f"GHCNh_{station}_2023.psv", station, START, END)
            for station in wrf.SITES}


def station_pairs(t3, weather, label, *, observations=None):
    pairs = []
    if observations is None:
        observations = site_observations(weather)
    for station in wrf.SITES:
        for qc, rows in observations[station].items():
            obs = wrf.nearest_observation(rows, END)
            if obs is not None:
                row = wrf.pair(t3, END, obs)
                if row is not None:
                    pairs.append(dict(case=label, station=station, qc=qc, **row))
    metrics = [wrf.summarize(label, qc, [row for row in pairs if row["qc"] == qc], len(wrf.SITES))
               for qc in ("blank", "passed", "additional_good")]
    return pairs, metrics


def evaluate(source, weather, out):
    data = files(source)
    first, last, init, t0, t3 = read_run(data)
    aux, ice = wrf.oisst_lookup(weather/f"oisst-avhrr-v02r01.{PREVIOUS}.nc", START, init)
    _, matched = wrf.fixed_probe(init, aux, ice)
    pairs, metrics = station_pairs(t3, weather, LABEL + "_GFS")
    water = init["LANDMASK"] == 0
    lakes = init["LAKEMASK"] != 0
    report = dict(scope="single_GFS_development_only", start=START.isoformat(), end=END.isoformat(),
                  program=t0["title"], initialization=init["title"],
                  effective=settings(data["namelist.output"]),
                  exits=data["exits.txt"].decode().splitlines(),
                  met_sst=["SST" in f for f in (first, last)],
                  met_flag_sst=[None if f["FLAG_SST"] is None else int(f["FLAG_SST"]) for f in (first, last)],
                  water=int(water.sum()), lakes=int(lakes.sum()), matched_lakes=int((matched & lakes).sum()),
                  wps_lake_diff=int(((first["LU_INDEX"] == 21) != lakes).sum()),
                  real_tsk_to_sst_max_abs_K=float(abs(init["TSK"] - init["SST"]).max()),
                  water_met_skt_to_real_sst_max_abs_K=float(abs(first["SKINTEMP"][water] - init["SST"][water]).max()),
                  met_to_real_land_diff=int((first["LANDMASK"] != init["LANDMASK"]).sum()),
                  met_skt_to_real_sst_max_abs_K=float(abs(first["SKINTEMP"][matched] - init["SST"][matched]).max()),
                  real_to_start=wrf.sst_delta(init, t0, matched), real_to_end=wrf.sst_delta(init, t3, matched),
                  sha256={k: hashlib.sha256(v).hexdigest() for k,v in sorted(data.items())})
    if "SST" in first:
        report["met_to_real"] = wrf.sst_delta(first, init, matched)
    out.mkdir(parents=True, exist_ok=False)
    (out/"single.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    wrf.write_rows(out/"single_metrics.csv", metrics)
    if pairs:
        wrf.write_rows(out/"single_pairs.csv", pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("weather", type=Path)
    parser.add_argument("out", type=Path)
    options = parser.parse_args()
    evaluate(options.run, options.weather, options.out)
