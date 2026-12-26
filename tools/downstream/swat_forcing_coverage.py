"""Check the original NAM archive for the requested 2017–2020 SWAT+ run."""
from __future__ import annotations

import argparse
import csv
from datetime import date
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from zipfile import ZipFile

from swat_native import digest

REFERENCE = Path(__file__).resolve().parents[2]/"docs/validation/downstream/swat/expanded"
SPECIES = ("nh4_wet","no3_wet","nh4_dry","no3_dry")
RELEASE = ("NAM_UMRB_SWAT+.7z", 5748310558, "md5:2aee3bfd7d8abb45175bbcf24a9a3a4b")


def parse_annual(blob, *, archival=False):
    """Enforce the four labelled series, widths and station keys of the published NAM format."""
    rows = [line.split() for line in blob.decode("latin1").splitlines() if line.strip()]
    if len(rows) < 3 or rows[1] != ["NUM_STA","TIMESTEP","MO_INIT","YR_INIT","NUM_AA"]:
        raise ValueError("Unexpected atmospheric deposition header")
    count, step, start_month, first, years = rows[2]
    count, first, years = int(count), int(first), int(years)
    if (step != "yr" or start_month != "0" or min(count,first,years) <= 0
            or len(rows) != 3 + 5 * count):
        raise ValueError("Unexpected annual atmospheric deposition catalogue")
    records, extras = {}, []
    for i in range(3, len(rows), 5):
        station, = rows[i]
        if station in records:
            raise ValueError("Duplicate atmospheric deposition station")
        records[station] = {}
        for label, values in zip(SPECIES, rows[i+1:i+5], strict=True):
            width = len(values)-1
            if values[-1] != label or not (width == years or (archival and width == years+1)):
                raise ValueError("Missing or reordered annual atmospheric data")
            series = tuple(map(float, values[:-1]))
            if not all(isfinite(x) and x >= 0 for x in series):
                raise ValueError("Invalid annual atmospheric deposition value")
            if width > years:
                extras.append(series[-1] == series[years-1])
            records[station][label] = series[:years]
    return first, first+years-1, records, extras


def verify_extension(original, successor, expected_sha256):
    """Check an independently sourced replacement. Never extrapolate or write an input here."""
    if sha256(successor).hexdigest() != expected_sha256:
        raise ValueError("Unexpected extension digest")
    start, stop, old, _ = parse_annual(original, archival=True)
    first, last, new, _ = parse_annual(successor)
    if first != start or last < 2020 or last <= stop or list(old) != list(new):
        raise ValueError("Atmospheric time span or station keys do not match")
    for station, values in old.items():
        for key, series in values.items():
            if new[station][key][:len(series)] != series:
                raise ValueError("Historical deposition values changed")
    if all(new[s][k][2020-first] == new[s][k][2019-first] for s in new for k in SPECIES):
        raise ValueError("All 2020 values repeat 2019, require independent provenance review")
    return last


def full_weather(blob, suffix, first=2017, last=2020):
    """Require exact daily coverage including the leap day, with no invalid values."""
    expected = [(str(y).encode(),str(d).encode()) for y in range(first,last+1)
                for d in range(1,(date(y+1,1,1)-date(y,1,1)).days+1)]
    cursor = 0
    for raw in blob.splitlines()[3:]:
        if not raw.strip():
            continue
        year, day, *values = raw.split()
        if not first <= int(year) <= last:
            continue
        if (cursor >= len(expected) or expected[cursor] != (year,day)
                or len(values) != (1 if suffix == "pcp" else 2)
                or not all(isfinite(float(v)) for v in values)
                or (suffix == "pcp" and float(values[0]) < 0)
                or (suffix == "tmp" and (float(values[0]) < float(values[1])
                                         or float(values[1]) <= -99))):
            return False
        cursor += 1
    return cursor == len(expected)


def point_coverage(blob):
    """Cross-check the annual row count and the actual years used for warm-up and scoring."""
    records = [r.split() for r in blob.splitlines()[1:] if r.strip()]
    count, header, *data = records
    if int(count[0]) != len(data) or header[3] != b"YRC":
        return False
    period = [r for r in data if 2017 <= int(r[3]) <= 2020]
    return ([int(row[3]) for row in period] == [2017,2018,2019,2020]
            and all(len(r) == len(header) and all(isfinite(float(v)) for v in r[6:])
                    for r in period))


def inspect(project, selected):
    huc = project.stem
    with ZipFile(project) as archive:
        names = {n.lower():n for n in archive.namelist() if "/" not in n}
        def read(name):
            return archive.read(names[name.lower()])
        def rows(name):
            return [r.split() for r in read(name).decode("latin1").splitlines()[2:] if r.strip()]
        atmosphere = read("atmo.cli")
        start, stop, series, extras = parse_annual(atmosphere, archival=True)
        weather = rows("weather-sta.cli")
        if {r[8] for r in weather} != set(series):
            raise ValueError("Unbound atmospheric station in "+huc)
        result = dict(huc=huc, enrolled=int(selected), first_year=start, last_year=stop,
                      stations=len(series), atmo_sha256=sha256(atmosphere).hexdigest(),
                      trailing_fields=len(extras), equal_to_last_declared=sum(extras),
                      covers_2017_2020=int(start <= 2017 and stop >= 2020))
        if selected:
            for column,suffix in [(2,"pcp"),(3,"tmp")]:
                files = {r[column] for r in weather}
                if files != {r[0] for r in rows(suffix+".cli")}:
                    raise ValueError("Unbound meteorological forcing in "+huc)
                result[suffix+"_files"] = len(files)
                result[suffix+"_complete"] = sum(full_weather(read(n),suffix) for n in files)
            recalls = rows("recall.rec")
            if any(r[1].startswith("in_") or r[2] != "3" for r in recalls):
                raise ValueError("Unverified upstream or point source in "+huc)
            result["annual_point_sources"] = len(recalls)
            result["point_sources_complete"] = sum(point_coverage(read(r[3])) for r in recalls)
        return result


def scan(data, metadata, output, extension=None):
    info = json.loads(metadata.read_bytes())
    record, = info["files"]
    if (info["id"] != 12750127 or (record["key"],record["size"],record["checksum"]) != RELEASE):
        raise ValueError("Recheck new NAM release and source compatibility")
    def table(name):
        with (REFERENCE/name).open(encoding="utf-8-sig",newline="") as stream:
            return list(csv.DictReader(stream))
    panel = {r["huc8"]:r["station_id"] for r in table("cases.csv")}
    projects = [r["huc"] for r in table("screening/projects.csv")]
    if len(set(projects)) != 132 or len(projects) != 132 or len(panel) != 30 or not panel.keys() <= set(projects):
        raise ValueError("Changed project roster")
    results = []
    for huc in sorted(projects):
        project = data/"basins"/(huc+".zip")
        if huc in panel:
            meta = json.loads((data/"usgs"/(panel[huc]+".2019.reach.json")).read_bytes())
            if digest(project) != meta["sha256"][project.name]:
                raise ValueError("Different frozen project archive")
        results.append(inspect(project,huc in panel))
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("w",encoding="utf8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(max(results,key=len)),lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print("Atmospheric coverage",sum(r["covers_2017_2020"] for r in results),"of",len(results))
    for key in ["stations","pcp_files","pcp_complete","tmp_files","tmp_complete",
                "annual_point_sources","point_sources_complete"]:
        print(key,sum(r[key] for r in results if r["enrolled"]))
    if extension:
        huc, filename, expected = extension
        if huc not in panel:
            raise ValueError("Extension outside the frozen cohort")
        with ZipFile(data/"basins"/(huc+".zip")) as archive:
            end = verify_extension(archive.read("atmo.cli"), Path(filename).read_bytes(), expected)
        print(huc, "extension structurally consistent through", end, "pending source review")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data","metadata","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--extension", nargs=3, metavar=("HUC8","ATMO","TRUSTED_SHA256"))
    scan(**vars(parser.parse_args()))
