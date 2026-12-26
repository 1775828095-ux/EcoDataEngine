"""Isolated 2020 forcing scenarios. Never extend the original NAM archive in place."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
from zipfile import ZipFile

import numpy as np

from swat_arms import ARMS, run
from swat_expand import targets
from swat_forcing_coverage import SPECIES, parse_annual
from swat_native import digest
from swat_results import score_basin
from swat_round3 import OLD, rows, table
from swat_tdep_pilot import append_year, annual_values
from swat_weather import BASINS

HUC = "07140103"
SITE = "07016500"
ROOT = OLD.parents[1]/"followup/swat6"
ARCHIVED = ROOT.parent/"swat4"
BOUNDARY = HUC + ".wbd.json"
KEYS = ("nh4_ww","no3_ww","precip_ww","nh4_dw","no3_dw","nred_dw","noxi_dw")
DRY = {"area_particle": ("nh4_dw","no3_dw"), "area_total": ("nred_dw","noxi_dw")}


def coverage(rings, transform, shape):
    """Intersection weights on each layer's native Albers grid, including holes."""
    from shapely.geometry import Polygon, box
    area = Polygon()
    for ring in rings:
        polygon = Polygon(ring)
        if not polygon.is_valid:
            raise ValueError("Invalid WBD ring")
        area = area.symmetric_difference(polygon)
    if area.area <= 0 or not area.is_valid:
        raise ValueError("Empty or invalid zone")
    left, bottom, right, top = area.bounds
    x0, y0, dx, dy = transform.c, transform.f, transform.a, -transform.e
    if dx <= 0 or dy <= 0 or transform.b or transform.d:
        raise ValueError("Grid is not north up")
    cells = []
    for i in range(int((y0-top)//dy), int((y0-bottom)//dy)+1):
        for j in range(int((left-x0)//dx), int((right-x0)//dx)+1):
            x, y = x0+j*dx, y0-i*dy
            weight = area.intersection(box(x,y-dy,x+dx,y)).area
            if weight > 0:
                if not (0<=i<shape[0] and 0<=j<shape[1]):
                    raise ValueError("Coverage incomplete")
                cells.append((i,j,weight))
    if not np.isclose(sum(r[2] for r in cells), area.area, rtol=1e-7, atol=0):
        raise ValueError("Area mismatch")
    return cells


def average(grid, cells):
    v = np.ma.asarray([grid[i,j] for i,j,_ in cells])
    if np.ma.is_masked(v) or not np.isfinite(v).all() or np.any(v<0):
        raise ValueError("Invalid TDep cell")
    return float(np.average(np.asarray(v), weights=[c[2] for c in cells]))


def inputs(work, previous):
    from rasterio.io import MemoryFile
    paths = {BOUNDARY: work/BOUNDARY}
    for key in KEYS:
        directory = work if key in DRY["area_total"] else previous/"tdep"
        paths[key+"-2020.zip"] = directory/(key+"-2020.zip")
    catalog = rows(ROOT/"sources.csv")
    if {r["file"] for r in catalog}!=set(paths) or any(
            digest(paths[r["file"]])!=r["sha256"] for r in catalog):
        raise ValueError("Unverified source files")
    wbd = json.loads(paths[BOUNDARY].read_bytes())
    zones = {r["attributes"]["huc12"]:r["geometry"]["rings"] for r in wbd["features"]}
    if (wbd["spatialReference"]["wkid"] != 5070 or wbd.get("exceededTransferLimit")
            or len(zones)!=len(wbd["features"]) or len(zones)!=20):
        raise ValueError("Boundary snapshot mismatch")
    values, masks = {z:{} for z in zones}, {}
    for key in KEYS:
        stem = key+"-2020"
        with ZipFile(paths[stem+".zip"]) as z:
            if b"Output_v2026.01" not in z.read(stem+".tif.xml"):
                raise ValueError("Unexpected EPA release")
            with MemoryFile(z.read(stem+".tif")) as mem, mem.open() as grid:
                if (grid.crs.to_epsg()!=5070 or grid.count!=1 or grid.scales!=(1.,)
                        or grid.offsets!=(0.,)):
                    raise ValueError("Unexpected TDep units or projection")
                index = (grid.transform, grid.shape)
                if index not in masks:
                    masks[index] = {k:coverage(v,*index) for k,v in zones.items()}
                data = grid.read(1,masked=True)
                for k,v in values.items():
                    cells = masks[index][k]
                    v[key] = average(data,cells)
                    v[key+"_cells"] = len(cells)
    table(work/"zonal.csv",[dict(zone=k,**v) for k,v in sorted(values.items())])
    return values


def build(original, values, kind):
    first,last,stations,_ = parse_annual(original,archival=True)
    if (first,last)!=(1960,2019) or set(stations)!=set(values):
        raise ValueError("Different original forcing")
    extra={}
    a,b = DRY[kind]
    for station in stations:
        v = values[station]
        extra[station] = annual_values((v["nh4_ww"],v["no3_ww"],v[a],v[b],v["precip_ww"]))
    return append_year(original,extra)


def solve(data, previous, work, values, kind):
    old = previous/"tdep-run"
    where = work/kind
    base = old/"swat"/HUC
    dest = where/"swat"/HUC
    dest.mkdir(exist_ok=True,parents=True)
    original = data/"basins"/(HUC+".zip")
    previous_zip = old/"basins"/original.name
    new = where/"basins"/original.name
    new.parent.mkdir(exist_ok=True,parents=True)
    records={r["arm"]:r for r in rows(ARCHIVED/"2020/receipts.csv") if r["huc"]==HUC}
    single=records["single"]
    if digest(original)!=single["original_zip_sha256"] or digest(previous_zip)!=single["project_sha256"]:
        raise ValueError("Original or reference archive changed")
    with ZipFile(original) as z:
        blob=build(z.read("atmo.cli"),values,kind)
        if not new.exists():
            with ZipFile(new,"x") as out:
                for key in z.namelist():
                    out.writestr(key,blob if key=="atmo.cli" else z.read(key))
        with ZipFile(new) as check:
            if (z.namelist()!=check.namelist() or check.read("atmo.cli")!=blob
                    or any(z.read(k)!=check.read(k) for k in z.namelist() if k!="atmo.cli")):
                raise ValueError("Unapproved change outside atmospheric forcing")
    if not (dest/"policy").exists():
        shutil.copytree(base/"policy",dest/"policy")
    if digest(dest/"policy/decisions.json")!=single["policy_sha256"]:
        raise ValueError("Transfer strategy changed")
    observed = SITE+".2020.csv"
    reach = SITE+".2020.reach.json"
    (where/"usgs").mkdir(exist_ok=True)
    if not (where/"usgs"/observed).exists():
        shutil.copyfile(old/"usgs"/observed,where/"usgs"/observed)
    if digest(where/"usgs"/observed)!=single["observations_sha256"]:
        raise ValueError("Observation changes")
    binding = json.loads((old/"usgs"/reach).read_bytes())
    if binding["sha256"][original.name]!=digest(previous_zip):
        raise ValueError("Reference model mismatch")
    binding.update(substitution=kind+" hypothetical atmospheric inputs only")
    binding["sha256"][original.name]=digest(new)
    (where/"usgs"/reach).write_text(json.dumps(binding,indent=2),encoding="utf8")
    link = (SITE,int(single["comid"]),int(single["channel"]))
    for arm in ARMS:
        if not (dest/(arm+".json")).exists():
            run(where,HUC,arm,binding=link,extra_outputs=() if HUC in BASINS else targets(data,HUC),year=2020)
        print(kind,arm,flush=True)
    scores,runs=score_basin(where,HUC,link,year=2020,verify_pairs=(dest/"pairs.csv").exists())
    for row in runs:
        record=records[row["arm"]]
        old_run=json.loads((base/(record["run"]+".json")).read_bytes())
        trial=json.loads((dest/(row["run"]+".json")).read_bytes())
        if (old_run["inputs"].keys()!=trial["inputs"].keys() or
                {k for k,v in trial["inputs"].items() if old_run["inputs"][k]!=v}!={"atmo.cli"}
                or digest(base/record["run"]/"atmo.cli")!=record["atmo_sha256"]
                or trial["archive_sha256"]!=digest(new)):
            raise ValueError("Trial differs from control beyond atmospheric deposition")
        row.update(scenario=kind,project_sha256=digest(new),
                   policy_sha256=digest(dest/"policy/decisions.json"),
                   atmo_sha256=trial["inputs"]["atmo.cli"])
    table(dest/"scores.csv",scores)
    table(dest/"receipts.csv",runs)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","previous","work"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    values=inputs(args.work,args.previous)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda kind:solve(args.data,args.previous,args.work,values,kind),DRY))
