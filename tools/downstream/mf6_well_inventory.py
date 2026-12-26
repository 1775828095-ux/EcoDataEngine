"""Screen public 1985–2015 USGS groundwater depth records for possible follow-up, not scoring."""
import argparse
from collections import defaultdict, Counter
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

if __package__:
    from .mf6_usgs_baseline import ID, MODEL, FILES, sha
else:
    from mf6_usgs_baseline import ID, MODEL, FILES, sha

API = "https://api.waterdata.usgs.gov/ogcapi/v0/collections/field-measurements/items?"
FIRST = (API+"f=json&limit=5000&parameter_code=72019&bbox=-88.94,33.65,-81.22,37.87"
         "&datetime=1985-01-01/2015-12-31")


def pages(cache):
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    cache.mkdir(exist_ok=True,parents=True)
    url = FIRST
    visited = set()
    with requests.Session() as session:
        session.mount("https://",HTTPAdapter(max_retries=Retry(total=3,backoff_factor=1,
                      status_forcelist=(502,503,504))))
        while url:
            if not url.startswith(API) or url in visited or len(visited) >= 100:
                raise ValueError("Invalid or repeated next page")
            visited.add(url)
            path = cache/(hashlib.sha256(url.encode()).hexdigest()+".json")
            if path.exists():
                batch = json.loads(path.read_bytes())
            else:
                r = session.get(url,timeout=(15,90),headers={"Accept-Encoding":"gzip"})
                r.raise_for_status()
                batch = r.json()
                if batch["numberReturned"] != len(batch["features"]):
                    raise ValueError("Incomplete page")
                path.write_bytes(r.content)
            yield batch["features"], sha(path)
            print(len(visited),batch["numberReturned"],flush=True)
            links = [r["href"] for r in batch["links"] if r["rel"]=="next"]
            if len(links)>1:
                raise ValueError("Ambiguous paging")
            url = links[0] if links else None


def candidate(feature, project, active, blocked):
    from math import floor
    p = feature["properties"]
    site = p["monitoring_location_id"]
    if (not site.startswith("USGS-") or p["parameter_code"] != "72019" or p["unit_of_measure"] != "ft"
            or p["approval_status"] != "Approved" or p["reading_type"] != "ReferencePrimary"
            or p.get("qualifier") != ["Static"] or not p.get("time") or not p.get("day")
            or p.get("value") is None or not np.isfinite(float(p["value"]))):
        return "quality_or_time", None
    if site[5:] in blocked:
        return "supplied_station", None
    geo = feature.get("geometry")
    if not geo or geo["type"] != "Point":
        return "no_location", None
    lon,lat = geo["coordinates"][:2]
    x,y = project(lon,lat)
    i,j = floor((1672785-y)/250),floor((x-644955)/250)
    if not (0<=i<active.shape[0] and 0<=j<active.shape[1] and active[i,j]==1):
        return "outside_active_domain", None
    stamp = datetime.fromisoformat(p["time"].replace("Z","+00:00"))
    if not 1985 <= stamp.year <= 2015:
        return "outside_period", None
    return "provisional", (site, stamp.year, i, j, p.get("vertical_datum") or "Unknown")


LOCATIONS = "https://api.waterdata.usgs.gov/ogcapi/v0/collections/monitoring-locations/items"


def metadata(ids, path):
    import requests
    if not ids or len(ids)>100:
        raise ValueError("Check station request size")
    if not path.exists():
        response = requests.get(LOCATIONS, params={"f":"json", "limit":100, "id":",".join(sorted(ids))},
                                timeout=(15,90))
        response.raise_for_status()
        path.write_bytes(response.content)
    rows = json.loads(path.read_bytes())["features"]
    if len(rows)!=len(ids) or {r["id"] for r in rows} != ids:
        raise ValueError("Metadata must cover exactly the screened sites")
    return rows


def screen(data, case, years, locations, days, project, supplied_cells):
    ids = {s for s in years if len(years[s])>=10 and len(locations[s])==1}
    path = data/"stations.json"
    rows = metadata(ids, path)
    top = np.loadtxt(case/(MODEL+".top"))
    bot = np.loadtxt(case/(MODEL+".bottoms"))
    types = Counter()
    result = []
    for feature in sorted(rows, key=lambda r:r["id"]):
        p = feature["properties"]
        site = feature["id"]
        if site!=p["id"] or p["site_type_code"]!="GW" or feature["geometry"]["type"]!="Point":
            raise ValueError("Unexpected site metadata")
        code = p["aquifer_type_code"] or "unknown"
        types[code]+=1
        if code!="U":
            continue
        i,j = next(iter(locations[site]))
        x,y = project(*feature["geometry"]["coordinates"][:2])
        if (i,j)!=((1672785-y)//250,(x-644955)//250):
            raise ValueError("Location metadata and records disagree")
        depth = p.get("well_constructed_depth")
        result.append(dict(site=site, row0=i, col0=j, first_year=min(years[site]),
                           last_year=max(years[site]), years=len(years[site]), dates=len(days[site]),
                           station_datum=p["vertical_datum"], aquifer=p["aquifer_code"],
                           same_as_supplied_cell=(i,j) in supplied_cells,
                           well_depth_m=None if depth is None else round(float(depth)*0.3048,3),
                           grid_thickness_m=round(float(top[i,j]-bot[i,j]),3)))
    return dict(metadata_source=LOCATIONS, metadata_sha256=sha(path), years_min_inventory=10,
                metadata_sites=len(rows), aquifer_types=types, unconfined_inventory=result,
                model_elevation_reference="msl, specific vertical datum not verified",
                verified_independent_head_count=0)


def main(data,case,cache,output):
    from pyproj import Transformer
    import csv
    if sha(data/"Data_Subdomain.zip","md5") != FILES["Data_Subdomain.zip"]:
        raise ValueError("Changed USGS calibration inventory")
    blocked, supplied_cells = set(), set()
    with ZipFile(data/"Data_Subdomain.zip") as z:
        names = [p for p in z.namelist() if p.endswith("_wl.csv")]
        if len(names)!=75:
            raise ValueError("Missing USGS model domains")
        for name in names:
            with z.open(name) as stream:
                for row in csv.DictReader(io.TextIOWrapper(stream, encoding="latin1")):
                    if row[""].startswith("w_"):
                        blocked.add(row[""][2:])
                        if name == ID+"_250_wl.csv":
                            supplied_cells.add((int(row["row"]),int(row["col"])))
    ref = (case/"usgs.model.reference").read_text(encoding="ascii")
    if not all(s in ref for s in ("xul 644955.000000","yul 1672785.000000","rotation 0")):
        raise ValueError("Unexpected Tennessee grid")
    project = Transformer.from_crs(4326,ref.split("proj4 ")[1].strip(),always_xy=True).transform
    active = np.loadtxt(case/(MODEL+".idomain"),dtype=np.int32)
    outcomes,datums = Counter(), Counter()
    years, locations = defaultdict(set), defaultdict(set)
    days = defaultdict(set)
    checksums, seen = [], set()
    for rows, checksum in pages(cache):
        checksums.append(checksum)
        for feature in rows:
            if feature["id"] in seen:
                raise ValueError("Duplicate USGS measurement identifier")
            seen.add(feature["id"])
            outcome, record = candidate(feature,project,active,blocked)
            outcomes[outcome] += 1
            if record:
                site,y,i,j,datum=record
                years[site].add(y)
                days[site].add(feature["properties"]["time"][:10])
                locations[site].add((i,j))
                datums[datum]+=1
    counts = Counter(len(v) for k,v in years.items() if len(locations[k])==1)
    summary = dict(domain=ID, source=FIRST, pages_sha256=checksums, records=len(seen),
                   excluded_well_ids=len(blocked), counts=outcomes, provisional_sites=len(years),
                   single_cell_sites_by_years=counts, record_reference=datums, used_in_scoring=0)
    summary.update(screen(data,case,years,locations,days,project,supplied_cells))
    output.write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")
    print(outcomes,datums,len(years),counts)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("data","case","cache","output"):
        cli.add_argument(name,type=Path)
    main(**vars(cli.parse_args()))
