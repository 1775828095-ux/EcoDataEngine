"""Read actual NC DEQ field tests, USGS well metadata and NOAA conversions."""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
from pyproj import Geod
from ecodata.mf67_conductivity import ncat_height, screen_k

if __package__:
    from . import mf6_usgs_baseline as base, mf6_glhymps as gl
else:
    import mf6_usgs_baseline as base
    import mf6_glhymps as gl

HERE = Path(__file__).resolve().parents[2] / "docs/validation/downstream/followup/mf67"
LOCATION = "https://api.waterdata.usgs.gov/ogcapi/v0/collections/monitoring-locations/items?f=json&limit=1000&bbox=-82.65,35.47,-82.63,35.5"
SOURCE = "https://www.ncwater.org/Reports_and_Publications/GWMS_Reports/Quality/Hydrogeology_and_Water_Quality_at_Bent_Creek_Research_Station%2C_Buncombe_County%2C_North_Carolina%2C_2002_-_2009.pdf#page=47"


def receipt(work, name, url, fetch, manifest):
    path = work / name
    if not path.exists() and fetch:
        import requests
        response = requests.get(url, timeout=45)
        response.raise_for_status()
        path.write_bytes(response.content)
    data = json.loads(path.read_bytes())
    manifest[name] = {"url":url, "sha256":base.sha(path)}
    return data


def records(work, fetch, manifest):
    locations = receipt(work, "locations.json", LOCATION, fetch, manifest)
    if any(link.get("rel") == "next" for link in locations.get("links", [])):
        raise ValueError("Incomplete USGS archive")
    sites = {}
    geo = Geod(ellps="WGS84")
    for item in locations["features"]:
        p = item["properties"]
        match = re.search(r"BENT CREEK RS MW-(\d[SI]) ", p["monitoring_location_name"])
        if match:
            if match[1] in sites:
                raise ValueError("Ambiguous USGS well")
            sites[match[1]] = item
    with (HERE / "bent.csv").open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            k = row["well"]
            item = sites[k]
            p = item["properties"]
            lon, lat = item["geometry"]["coordinates"]
            # The well report gives unsigned west longitude. Check site identity before pairing.
            offset = geo.inv(lon,lat,float(row["longitude"]),float(row["latitude"]))[2]
            bottom = float(row["screen_bottom_ft"])
            if not (offset <= 32 and p["original_horizontal_datum"] == "NAD83"
                    and p["vertical_datum"] == "NGVD29" and p["well_constructed_depth"] == bottom
                    and p["horizontal_positional_accuracy"] == "Accurate to + or - 1 sec."
                    and p["site_type_code"] == "GW" and p["altitude_accuracy"] > 0):
                raise ValueError(f"Check construction or survey for {k}")
            raw = round(p["altitude"] * .3048, 6)
            url = (f"https://geodesy.noaa.gov/api/ncat/llh?lat={lat:.10f}&lon={lon:.10f}&orthoHt={raw}"
                   "&inDatum=NAD83(2011)&outDatum=NAD83(2011)&inVertDatum=NGVD29&outVertDatum=NAVD88")
            doc = receipt(work, k+".json", url, fetch, manifest)
            land, sigma = ncat_height(doc, lat, lon, raw)
            # One second on both axes, use the longer geodesic diagonal.
            radius = max(geo.inv(lon, lat, lon+1/3600, lat+delta/3600)[2] for delta in (-1,1))
            yield dict(position_uncertainty_m=radius, well=p["id"], label="BC-"+k, source=SOURCE, method="slug_test",
                       material=row["material"], aquifer=p["aquifer_code"], k=float(row["k_ft_day"]),
                       unit="ft/d", latitude=lat, longitude=lon, position_difference_m=offset,
                       vertical_datum="NAVD88", screen_top_m=land-float(row["screen_top_ft"])*.3048,
                       screen_bottom_m=land-bottom*.3048, uncertainty_m=p["altitude_accuracy"]*.3048+sigma,
                       distance_to_nc144_m=geo.inv(lon,lat,-82.6283333333333,35.3027777777778)[2])


def run(work, dest, fetch=False):
    manifest = {}
    points = list(records(work, fetch, manifest))
    prior = json.loads((HERE.parent/"mf66/baseline.json").read_bytes())
    case = work / "base/case"
    audit = json.loads((work/"base/audit.json").read_bytes())
    for key in ("solver_sha256", "inputs", "head_sha256", "budget_sha256"):
        if prior[key] != audit[key]:
            raise ValueError(f"Baseline changed at {key}")
    if not audit["normal"] or audit["exit"] != 0:
        raise ValueError("Solver did not finish")
    for filename, digest in audit["inputs"].items():
        if base.sha(case/filename) != digest:
            raise ValueError("Grid file changed")
    for suffix, key in ((".hds","head_sha256"), (".cbc","budget_sha256")):
        if base.sha(case/(base.MODEL+suffix)) != audit[key]:
            raise ValueError(f"Unverified output {suffix}")
    def grid(name):
        return np.loadtxt(case/(base.MODEL+name)).reshape(base.SHAPE)
    reference = json.loads((HERE.parent/"mf64/verification.json").read_bytes())
    head = float(base.read_head(case/(base.MODEL+".hds"))[reference["row0"],reference["col0"]])
    check = screen_k(points, crs=gl.grid(case), west=644955, north=1672785, dx=250, dy=250,
                     active=grid(".idomain"), top=grid(".top"), bottom=grid(".bottoms"),
                     primary=grid("_1.hk"), aquifer=reference["well"]["aquifer"],
                     material="saprolite", vertical_datum="NAVD88", reserved={reference["well"]["site"]})
    report = dict(archive=manifest, inputs=points, checks=check, native_head_m=head,
                  reference_m=reference["observed_head_m"], rmse_m=abs(head-reference["observed_head_m"]),
                  confirmed_effective_cells=len(check["accepted"]), point_matches=sum(
                      row["point_match"] for row in check["records"]))
    dest.mkdir(exist_ok=True,parents=True)
    for name, contents in (("verification",report), ("baseline",audit)):
        (dest/(name+".json")).write_text(json.dumps(contents, indent=2, allow_nan=False)+"\n",
                                        encoding="utf8", newline="\n")
    print(check["status"], report["point_matches"], report["rmse_m"])


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work",type=Path)
    parser.add_argument("dest",type=Path)
    parser.add_argument("--fetch",action="store_true")
    run(**vars(parser.parse_args()))
