"""Audit HUC06 daily wells without screening candidates by simulated heads."""
import argparse
import csv
from datetime import date
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np

if __package__:
    from . import mf6_usgs_baseline as base, mf6_independent_well as prior
else:
    import mf6_usgs_baseline as base
    import mf6_independent_well as prior


URLS = {
    "ts.json": "https://api.waterdata.usgs.gov/ogcapi/v0/collections/time-series-metadata/items?f=json&limit=5000&parameter_code=72019&bbox=-88.94,33.65,-81.22,37.87",
    "metadata.json": "https://api.waterdata.usgs.gov/ogcapi/v0/collections/monitoring-locations/items?f=json&limit=100&id=USGS-360543084343101,USGS-342718087285601,USGS-345403085160001,USGS-351428085003600,USGS-350034086422800,USGS-352315082484401,USGS-351808082374302,USGS-353922083345600",
    "tn.html": "https://www.usgs.gov/apps/ngwmn/provider/USGS/site/351428085003600/",
    "03pp01.json": "https://api.waterdata.usgs.gov/ogcapi/v0/collections/daily/items?f=json&limit=20000&monitoring_location_id=USGS-345403085160001&parameter_code=72019&datetime=1985-01-01/2015-12-31",
    "ngw.html": "https://www.usgs.gov/apps/ngwmn/provider/USGS/site/345403085160001/",
    "noaa.json": "https://geodesy.noaa.gov/api/ncat/llh?lat=34.9011944444&lon=-85.2662222222&orthoHt=225.552&inDatum=NAD83(2011)&outDatum=NAD83(2011)&inVertDatum=NGVD29&outVertDatum=NAVD88",
    "360543084343101.mean.json": "https://api.waterdata.usgs.gov/ogcapi/v0/collections/daily/items?f=json&limit=20000&monitoring_location_id=USGS-360543084343101&parameter_code=72019&datetime=1985-01-01/2015-12-31&statistic_id=00003",
    "342718087285601.mean.json": "https://api.waterdata.usgs.gov/ogcapi/v0/collections/daily/items?f=json&limit=20000&monitoring_location_id=USGS-342718087285601&parameter_code=72019&datetime=1985-01-01/2015-12-31&statistic_id=00003",
    "351428085003600.mean.json": "https://api.waterdata.usgs.gov/ogcapi/v0/collections/daily/items?f=json&limit=20000&monitoring_location_id=USGS-351428085003600&parameter_code=72019&datetime=1985-01-01/2015-12-31&statistic_id=00003",
    "350034086422800.mean.json": "https://api.waterdata.usgs.gov/ogcapi/v0/collections/daily/items?f=json&limit=20000&monitoring_location_id=USGS-350034086422800&parameter_code=72019&datetime=1985-01-01/2015-12-31&statistic_id=00003"
}
GA = "345403085160001"
TN = "351428085003600"


def require(valid, why):
    if not valid:
        raise ValueError(why)


def features(batch):
    rows = batch["features"]
    require(len(rows) == batch["numberReturned"] and not any(
        link["rel"] == "next" for link in batch["links"]), "Incomplete extract")
    return rows


def coverage(rows, site):
    days = set()
    for row in rows:
        p = row["properties"]
        require(p["monitoring_location_id"] == site["id"] and site["geometry"] == row["geometry"]
                and p["parameter_code"] == "72019" and p["statistic_id"] == "00003"
                and p["unit_of_measure"] == "ft", "Invalid daily record")
        if p["approval_status"] != "Approved" or p.get("qualifier") not in (None, []):
            continue
        day = date.fromisoformat(p["time"])
        require(day not in days and 1985 <= day.year <= 2015 and math.isfinite(float(p["value"])),
                "Duplicate, nonfinite or out-of-range record")
        days.add(day)
    return len(days), len({(d.year, d.month) for d in days})


def screen(html, site, transform=None):
    log = json.JSONDecoder().raw_decode(html.split("window.wellLog = ")[1])[0]
    p = site["properties"]
    require("search_site_no=" + site["id"][5:] + "&" in log["link"]["url"]
            and log["elevation"] == dict(scheme=p["vertical_datum"], unit="ft", value=p["altitude"]),
            "Wrong site or datum")
    intervals = set()
    for c in log["construction"]:
        if c["type"] == "screen":
            require(c["position"]["unit"] == "ft", "Unexpected depth unit")
            pair = c["position"]["coordinates"]
            intervals.add((pair["start"], pair["end"]))
    require(len(intervals) == 1, "Ambiguous completion")
    shallow, deep = intervals.pop()
    land = p["altitude"] * prior.FT
    if p["vertical_datum"] != "NAVD88":
        t = transform or {}
        require(t.get("srcVertDatum") == p["vertical_datum"] == "NGVD29"
                and t["destVertDatum"] == "NAVD88" and t["heightUnits"] == "m"
                and abs(float(t["srcOrthoht"]) - land) < .0005
                and np.allclose([float(t["srcLon"]), float(t["srcLat"])],
                                site["geometry"]["coordinates"], atol=1e-8, rtol=0),
                "No valid vertical transformation")
        land = float(t["destOrthoht"])
    require(0 <= shallow < deep and math.isfinite(land), "Invalid screen position")
    return dict(interval_ft=[shallow, deep], land_m=land, low_m=land-deep*prior.FT,
                high_m=land-shallow*prior.FT, altitude_accuracy_m=p["altitude_accuracy"]*prior.FT)


def inventory(data, previous, work):
    from pyproj import Transformer
    case = work/"baseline/case"
    def read(name):
        return json.loads((work/name).read_bytes())
    rows = features(read("ts.json"))
    daily = [f for f in rows if f["properties"]["statistic_id"] == "00003"]
    domain = np.loadtxt(case/(base.MODEL+".idomain"), dtype=np.int32)
    trans = Transformer.from_crs(4326, prior.gl.grid(case), always_xy=True)
    result = {}
    skipped = {}
    for row in daily:
        p = row["properties"]
        if not (p["begin"] and p["end"] and p["begin"][:10] < "1985-02-01"
                and p["end"][:10] >= "2015-12-01"):
            continue
        k = p["monitoring_location_id"][5:]
        require(k not in result and k not in skipped, "Ambiguous series")
        x, y = trans.transform(*row["geometry"]["coordinates"])
        i, j = math.floor((1672785-y)/250), math.floor((x-644955)/250)
        if not (0 <= i < domain.shape[0] and 0 <= j < domain.shape[1] and domain[i,j] == 1):
            skipped[k] = [i, j]
            continue
        result[k] = dict(row0=i, col0=j, geometry=row["geometry"], reasons=[])
    sites = {s["id"][5:]: s for s in features(read("metadata.json"))}
    require(result.keys() == sites.keys(), "Refresh well inventory")
    archive = data/"Data_Subdomain.zip"
    require(base.sha(archive, "md5") == base.FILES[archive.name], "Modified calibration set")
    with ZipFile(archive) as z:
        inventory_bytes = z.read(base.ID+"_250_wl.csv")
    cells = {(int(r["row"]), int(r["col"])) for r in csv.DictReader(
        io.StringIO(inventory_bytes.decode("latin1")))}
    for k, r in sorted(result.items()):
        i, j = r["row0"], r["col0"]
        site = sites[k]
        p = site["properties"]
        require(site["geometry"] == r["geometry"] and p["site_type_code"] == "GW"
                and site["id"] == p["id"] == "USGS-"+k, "Site mismatch")
        r.update(name=p["monitoring_location_name"], aquifer=p["aquifer_code"],
                 type=p["aquifer_type_code"], datum=p["vertical_datum"])
        if k.encode() in inventory_bytes or (i,j) in cells:
            r["reasons"].append("calibration")
            continue
        if r["type"] != "U":
            r["reasons"].append("not_unconfined")
        if site["id"] == prior.SITE:
            raw = json.loads((previous/"daily.nc.json").read_bytes())
            stats = prior.daily(raw, r["geometry"])
            r.update(days=stats["accepted"], months=stats["months"])
            continue
        source = "03pp01.json" if k == GA else k+".mean.json"
        r["days"], r["months"] = coverage(features(read(source)), site)
        if r["months"] < 372:
            r["reasons"].append("incomplete_months")
        if r["type"] == "U":
            require(k in (GA,TN), "New screen evidence needed")
            html = (work/("ngw.html" if k == GA else "tn.html")).read_text(encoding="utf8")
            interval = screen(html, site, read("noaa.json") if k == GA else None)
            for suffix in ["top","bottoms"]:
                interval[suffix] = float(np.loadtxt(case/(base.MODEL+"."+suffix),
                                                      skiprows=i, max_rows=1)[j])
            r["screen"] = interval
            if not interval["bottoms"] <= interval["low_m"] < interval["high_m"] <= interval["top"]:
                r["reasons"].append("screen_outside_layer")
    accepted = [k for k, r in result.items() if not r["reasons"]]
    require(accepted == [prior.SITE[5:]], "Review any new sites before scoring")
    return dict(urls=URLS, sha256={k:base.sha(work/k) for k in URLS}, series=len(rows),
                daily_series=len(daily), outside_or_inactive=skipped, active=result,
                new_eligible_wells=0, previous_site=accepted[0])


def main(data, previous, work, out, fetch=False):
    if fetch:
        import requests
        for name, url in URLS.items():
            if not (work/name).exists():
                response = requests.get(url, timeout=90)
                response.raise_for_status()
                (work/name).write_bytes(response.content)
    audit = inventory(data, previous, work)
    out.mkdir(exist_ok=True, parents=True)
    def save(name, obj):
        (out/name).write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n",
                              encoding="utf8", newline="\n")
    save("inventory.json", audit)
    reports = [json.loads((p/"baseline/audit.json").read_bytes()) for p in [previous,work]]
    for k in ["solver_sha256", "archives", "inputs", "head_sha256", "budget_sha256"]:
        require(reports[0][k] == reports[1][k], "Changed replay "+k)
    require(reports[1]["normal"] and reports[1]["exit"] == 0, "Solver failed")
    save("baseline.json", reports[1])
    # Recheck the original well with a fresh solve, using the same QC and isolation rules.
    import shutil
    for key in prior.URLS:
        if not (work/key).exists():
            shutil.copyfile(previous/key,work/key)
        require(base.sha(work/key) == base.sha(previous/key), "Changed well evidence")
    prior.main(data,work,out/"replay.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["data","previous","work","out"]:
        parser.add_argument(arg,type=Path)
    parser.add_argument("--fetch",action="store_true")
    main(**vars(parser.parse_args()))
