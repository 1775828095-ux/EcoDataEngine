"""Independent sensitivity only: 2020 EPA TDep forcing, never a NAM observation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import shutil
from zipfile import ZipFile

from swat_arms import ARMS, run
from swat_calendar import freeze_reference
from swat_expand import targets
from swat_forcing_coverage import parse_annual, SPECIES, verify_extension
from swat_native import digest
from swat_results import score_basin
from swat_round3 import OLD, rows, table
from swat_weather import BASINS

# Four shortest previously timed single-source runs. No 2020 scores used.
PILOT = ("07050003", "07030002", "07030003", "07140103")
LAYERS = ("nh4_ww", "no3_ww", "nh4_dw", "no3_dw", "precip_ww")


def annual_values(values):
    """kg N/ha divided by cm rainfall gives 10 mg N/L per unit. Dry inputs are kg N/ha/y."""
    wet_a, wet_n, dry_a, dry_n, rain = values
    if not all(math.isfinite(v) and v >= 0 for v in values) or not rain:
        raise ValueError("Invalid atmospheric sample")
    return (10*wet_a/rain, 10*wet_n/rain, dry_a, dry_n)


def verify_grids(folder):
    expected = {f"{k}-{y}.zip" for k in LAYERS for y in (2019,2020)}
    for row in rows(OLD.parents[1]/"followup/swat4/sources.csv"):
        key = row["file"]
        if key not in expected or digest(folder/key)!=row["sha256"]:
            raise ValueError("Unrecognized TDep archive")
        expected.remove(key)
    if expected:
        raise ValueError("Incomplete TDep inventory")


def sample(folder, positions, year):
    from rasterio.io import MemoryFile
    from rasterio.warp import transform
    columns = []
    for key in LAYERS:
        stem = f"{key}-{year}"
        with ZipFile(folder/(stem+".zip")) as z:
            if z.namelist().count(stem+".tif") != 1 or b"Output_v2026.01" not in z.read(stem+".tif.xml"):
                raise ValueError("Wrong TDep product")
            with MemoryFile(z.read(stem+".tif")) as mem, mem.open() as grid:
                if grid.count != 1 or grid.crs.to_epsg() != 5070 or grid.scales != (1.,) or grid.offsets != (0.,):
                    raise ValueError("Unexpected grid, projection or scaling")
                x, y = transform('EPSG:4326', grid.crs, *zip(*positions))
                samples = []
                for xy, value in zip(zip(x, y), grid.sample(zip(x, y), masked=True), strict=True):
                    i, j = grid.index(*xy)
                    if not (0 <= i < grid.height and 0 <= j < grid.width) or value.mask.any():
                        raise ValueError("Missing or uncovered grid point")
                    samples.append(float(value[0]))
                columns.append(samples)
    return [annual_values(row) for row in zip(*columns, strict=True)]


def append_year(blob, series):
    first, last, stations, _ = parse_annual(blob, archival=True)
    if first != 1960 or last != 2019 or list(stations) != list(series):
        raise ValueError("Unexpected NAM history or station keys")
    lines = ["Independent EPA TDep sensitivity 2020; not historical NAM",
             "NUM_STA TIMESTEP MO_INIT YR_INIT NUM_AA",f"{len(series)} yr 0 1960 61"]
    for station, source in stations.items():
        lines.append(station)
        for key, extra in zip(SPECIES, series[station], strict=True):
            lines.append(" ".join(map(str, source[key]))+f" {extra:.9f} {key}")
    res = ("\r\n".join(lines)+"\r\n").encode("ascii")
    verify_extension(blob, res, hashlib.sha256(res).hexdigest())
    return res


def extend(archive, grids, huc):
    with ZipFile(archive/"basins"/(huc+".zip")) as z:
        original = z.read("atmo.cli")
        _, _, stations, _ = parse_annual(original, archival=True)
        positions = []
        for key in stations:
            _, _, lat, lon, _ = z.read(key+".pcp").splitlines()[2].split()
            positions.append((float(lon), float(lat)))
    values = sample(grids, positions, 2020)
    historical = sample(grids, positions, 2019)
    evidence = []
    for (key, src), xy, prev, now in zip(stations.items(), positions, historical, values, strict=True):
        row = dict(huc=huc, zone=key, longitude=xy[0], latitude=xy[1])
        for name, a, b in zip(SPECIES,prev,now,strict=True):
            row["nam_2019_"+name] = src[name][-1]
            row["epa_2019_"+name] = round(a,9)
            row["epa_2020_"+name] = round(b,9)
        evidence.append(row)
    return append_year(original,dict(zip(stations,values,strict=True))),evidence


def pilot(archive, prev, parent, row):
    h = row["huc8"]
    if h not in PILOT:
        raise ValueError("Not in registered pilot")
    work = parent/"tdep-run"
    output = work/"swat"/h
    output.mkdir(parents=True,exist_ok=True)
    a, b = archive/"basins"/(h+".zip"), work/"basins"/(h+".zip")
    b.parent.mkdir(parents=True,exist_ok=True)
    freeze_reference(archive,work,row,2020)
    blob, evidence = extend(archive,parent/"tdep",h)
    registered = {v["huc"]:v for v in rows(OLD.parents[1]/"followup/swat4/coverage.csv")}[h]
    if registered["input_zip"]!=digest(a) or registered["site"]!=row["station_id"]:
        raise ValueError("Different source or station")
    with ZipFile(a) as source:
        verify_extension(source.read("atmo.cli"), blob, registered["derived_atmo"])
    table(output/"forcing.csv",evidence)
    if not b.exists():
        with ZipFile(a) as source, ZipFile(b,"x") as dest:
            for name in source.namelist():
                dest.writestr(name,blob if name=="atmo.cli" else source.read(name))
    with ZipFile(a) as source, ZipFile(b) as dest:
        if (source.namelist()!=dest.namelist() or dest.read("atmo.cli")!=blob or
                any(source.read(k)!=dest.read(k) for k in source.namelist() if k!="atmo.cli")):
            raise ValueError("Unexpected changes to paired archives")
    # Keep the original station metadata intact in ARCHIVE. The new pilot
    # binds the very same gauge to a derivative checked byte-for-byte above.
    binding_path = work/"usgs"/(row["station_id"]+".2020.reach.json")
    meta = json.loads(binding_path.read_bytes())
    if meta["sha256"][a.name] != digest(a):
        raise ValueError("Reference is not bound to original archive")
    meta.update(nam_original_sha256=digest(a), substitution="EPA TDep 2020 atmo.cli only")
    meta["sha256"][b.name] = digest(b)
    binding_path.write_text(json.dumps(meta,indent=2),encoding="utf8")
    source = prev/"holdout/swat"/h/"policy"
    policy = output/"policy"
    policy.mkdir(exist_ok=True)
    for f in [source/"decisions.json",*source.glob("*.csv")]:
        if not (policy/f.name).exists():
            shutil.copyfile(f,policy/f.name)
        if digest(policy/f.name)!=digest(f):
            raise ValueError("Policy changed")
    for zone, rec in json.loads((policy/"decisions.json").read_bytes()).items():
        if (rec["refitted"] is not False or rec["application_year"]!=2020 or
                rec["frozen_policy_sha256"]!=digest(prev/"replay/swat"/h/"policy"/zone/"audit.json")):
            raise ValueError("2019 mapping changed")
    binding = row["station_id"],int(row["comid"]),int(row["channel"])
    for arm in ARMS:
        if not (output/(arm+".json")).exists():
            run(work,h,arm,binding=binding,extra_outputs=() if h in BASINS else targets(archive,h),year=2020)
        print(h,arm,flush=True)
    scores, receipts = score_basin(work,h,binding,year=2020,verify_pairs=(output/"pairs.csv").exists())
    for record in receipts:
        manifest = json.loads((output/(record["run"]+".json")).read_bytes())
        if manifest["archive_sha256"]!=digest(b) or manifest["inputs"]["atmo.cli"]!=hashlib.sha256(blob).hexdigest():
            raise ValueError("Different derivative archive or atmospheric series")
        record.update(original_zip_sha256=digest(a),derived_atmo_sha256=manifest["inputs"]["atmo.cli"],
                      policy_sha256=digest(policy/"decisions.json"))
    table(output/"scores.csv",scores)
    table(output/"receipts.csv",receipts)


def coverage(archive, parent):
    """Check all 30 cases for independent layers. Do not enroll them for solving."""
    grids = parent/"tdep"
    verify_grids(grids)
    summary=[]
    for r in rows(OLD/"cases.csv"):
        h = r["huc8"]
        src = archive/"basins"/(h+".zip")
        if digest(src)!=json.loads((archive/"usgs"/(r["station_id"]+".2019.reach.json")).read_bytes())["sha256"][src.name]:
            raise ValueError("Original source changed")
        blob, points = extend(archive,grids,h)
        count = sum(v["nam_2019_"+key]!=v["epa_2019_"+key] for key in SPECIES for v in points)
        summary.append(dict(huc=h, site=r["station_id"], stations=len(points),
                            changed_vs_original_2019=count, tdep_2020_values=4*len(points),
                            input_zip=digest(src), derived_atmo=hashlib.sha256(blob).hexdigest(),
                            enrolled=int(h in PILOT)))
    table(parent/"coverage.csv",summary)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("archive","prev","parent"):
        p.add_argument(name,type=Path)
    p.add_argument("--coverage-only",action="store_true")
    args=p.parse_args()
    if args.coverage_only:
        coverage(args.archive,args.parent)
        raise SystemExit(0)
    verify_grids(args.parent/"tdep")
    roster={r["huc8"]:r for r in rows(OLD/"cases.csv")}
    with ThreadPoolExecutor(max_workers=3) as ex:
        list(ex.map(lambda h:pilot(args.archive,args.prev,args.parent,roster[h]),PILOT))
