"""Audit original NAM snapshots against pre-2019 daily USGS evidence. No scoring."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]/"docs/validation/downstream"
CASES = ROOT/"swat/expanded/cases.csv"
BASE = "https://api.waterdata.usgs.gov/ogcapi/v1/collections/"
DAYS = {f"2018-07-0{i}" for i in range(1,8)}


def table(file,key):
    with file.open(encoding="utf8") as stream:
        return {row[key]:row for row in csv.DictReader(stream)}


def download(ids, cache):
    cache.mkdir(parents=True, exist_ok=False)
    where = "monitoring_location_id IN (" + ",".join(repr("USGS-"+k) for k in ids) + ")"
    for name, endpoint, filters in (("metadata","time-series-metadata",{}),
                                    ("daily2018","daily",{"datetime":"2018-07-01/2018-07-07"})):
        query = urlencode(dict(f="json",limit=1000,parameter_code="00060",
                               statistic_id="00003",filter=where,**filters))
        with urlopen(BASE+endpoint+"/items?"+query,timeout=45) as stream:
            (cache/(name+".json")).write_bytes(stream.read())


def observations(cache, ids):
    results = defaultdict(dict)
    meta = {}
    for name in ("metadata","daily2018"):
        data = json.loads((cache/(name+".json")).read_bytes())
        for feature in data["features"]:
            p = feature["properties"]
            site = p["monitoring_location_id"].removeprefix("USGS-")
            if site not in ids or (p["parameter_code"],p["statistic_id"]) != ("00060","00003"):
                raise ValueError("Unexpected station or parameter")
            if name == "metadata":
                if p["computation_period_identifier"] == "Daily":
                    meta[feature["id"]] = (site,p["begin"][:10],p["end"][:10])
                continue
            day = p["time"]
            if day not in DAYS or day in results[site]:
                raise ValueError("Duplicated or displaced daily value")
            sid = p["time_series_id"]
            station,begin,end = meta[sid]
            if (station!=site or not begin<=day<=end or p["unit_of_measure"]!="ft^3/s"
                    or not math.isfinite(float(p["value"]))):
                raise ValueError("Daily discharge mismatch")
            results[site][day] = (sid,begin,p["approval_status"]=="Approved",not p["qualifier"])
    if set(results)!=set(ids) or any(set(days)!=DAYS for days in results.values()):
        raise ValueError("Incomplete July probe")
    return results


def inspect(path,site):
    with ZipFile(path) as z:
        config = z.read("time.sim").splitlines()[-1].split()
        cal = z.read("calibration.cal")
        manifest = z.read("object.prt")
        row = dict(huc=path.stem,start=int(config[1]),end=int(config[3]),
                   calibration_sha256=hashlib.sha256(cal).hexdigest(),
                   object_sha256=hashlib.sha256(manifest).hexdigest(),
                   fdc_label=b"NAM_CAL_FDC" in cal.splitlines()[0],
                   combo=(path.stem+"_Combo.png") in z.namelist())
        if not site:
            return row
        chan = site["channel"]
        matches = [r[4].decode() for line in manifest.splitlines()[2:]
                   if (r := line.split()) and r[1:4]==[b"sdc",chan.encode(),b"tot"]]
        output = ""
        if matches:
            output, = matches
            if output not in (f"comid_{site['comid']}.out",f"fish_comid_{site['comid']}.out"):
                raise ValueError("Unexpected output alias")
            data = z.read(output).splitlines()
            if (data[1].split()[:4]!=[b'1',b'1',b'1',b'2000'] or
                    data[-1].split()[:4]!=[b'365',b'12',b'31',b'2018']):
                raise ValueError("Archived output dates changed")
        row.update(site=site["station_id"],channel=chan,comid=site["comid"],archived=output,
                   station_used_for_calibration="unknown")
        return row


def write(path, rows):
    with path.open("x",encoding="utf8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(basins,cache,out,fetch=False):
    cases=table(CASES,"huc8")
    receipt=table(ROOT/"followup/swat8review/inputs.csv","huc")
    ids=[c["station_id"] for c in cases.values()]
    if fetch:
        download(ids,cache)
    records=observations(cache,ids)
    inventory,stations=[],[]
    for path in sorted(basins.glob("????????.zip")):
        h=path.stem
        entry=inspect(path,cases.get(h))
        inventory.append({key:entry[key] for key in ("huc","start","end","calibration_sha256",
                                                     "object_sha256","fdc_label","combo")})
        if h not in cases:
            continue
        if entry["calibration_sha256"]!=receipt[h]["calibration_sha256"]:
            raise ValueError("Original and replay parameters differ")
        sample=records[entry["site"]]
        series, = {r[0] for r in sample.values()}
        stations.append(dict(**entry,series_id=series,series_begin=sample[min(DAYS)][1],
                             finite_days=len(sample),approved=sum(r[2] for r in sample.values()),
                             approved_without_qualifier=sum(r[2] and r[3] for r in sample.values())))
    if len(inventory)!=132 or len(stations)!=30:
        raise ValueError("Incomplete archive")
    out.mkdir(parents=True,exist_ok=False)
    write(out/"projects.csv",inventory)
    write(out/"stations.csv",stations)
    print("Approved",sum(r["approved"] for r in stations),"unqualified",sum(
        r["approved_without_qualifier"] for r in stations))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("basins","cache","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--fetch",action="store_true")
    args=parser.parse_args()
    run(args.basins,args.cache,args.out,args.fetch)
