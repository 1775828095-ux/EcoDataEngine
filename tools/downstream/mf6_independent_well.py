"""Validate the frozen HUC06 native baseline against one independent regolith well.

The borehole construction interval is transcribed from USGS OFR 92-57, PDF page 40,
not inferred from the hole depth. GLHYMPS is checked but never used as a replacement.
"""
import argparse
from collections import Counter
from datetime import date
import json
from math import floor, isfinite
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np

if __package__:
    from . import mf6_glhymps as gl, mf6_usgs_baseline as base
else:
    import mf6_glhymps as gl
    import mf6_usgs_baseline as base

SITE = "USGS-351808082374302"
API = "https://api.waterdata.usgs.gov/ogcapi/v0/collections/"
URLS = {
    "daily.nc.json": API + "daily/items?f=json&limit=20000&monitoring_location_id="
                     + SITE + "&parameter_code=72019&datetime=1985-01-01/2015-12-31",
    "site.json": API + "monitoring-locations/items/" + SITE + "?f=json",
    "metafile.xml": "https://www.sciencebase.gov/catalog/file/get/631405c5d34e36012efa3190?name=zell2020_wrr.xml",
    "screen.pdf": "https://pubs.usgs.gov/of/1992/0057/report.pdf",
}
PDF_SHA = "212aa2aec30140a8a88cc935ccc0d7bf9f137f6fd99c5a7ccc88a527d5b41237"
FT = 0.3048


def check_well(site, datum, bottom, top):
    p = site["properties"]
    if not (site["id"] == p["id"] == SITE and p["site_type_code"] == "GW"
            and p["aquifer_type_code"] == "U" and p["aquifer_code"] == "100RGLT"
            and p["well_constructed_depth"] == 58 and p["hole_constructed_depth"] == 70
            and p["vertical_datum"] == "NAVD88" and p["vertical_datum_name"] == datum
            and datum == "North American Vertical Datum of 1988"):
        raise ValueError("Check site, screen, aquifer or vertical datum")
    land = float(p["altitude"]) * FT
    low, high = land - 58 * FT, land - 15 * FT
    if not bottom <= low < high <= top:
        raise ValueError("Screen outside model layer")
    return dict(site=SITE, aquifer=p["aquifer_code"], vertical_datum=p["vertical_datum"],
                land_m=land, altitude_accuracy_m=p["altitude_accuracy"]*FT,
                screen_bottom_m=low, screen_top_m=high, layer_bottom_m=bottom, layer_top_m=top)


def daily(batch, geometry):
    """One approved, non-estimated daily mean per day. No annual replication."""
    rows = batch["features"]
    if (len(rows) != batch["numberReturned"] or any(
            link["rel"] == "next" for link in batch["links"])):
        raise ValueError("Incomplete daily extract")
    days = {}
    rejected = Counter()
    for feature in rows:
        p = feature["properties"]
        if (p["monitoring_location_id"] != SITE or p["parameter_code"] != "72019"
                or p["unit_of_measure"] != "ft" or feature["geometry"] != geometry):
            raise ValueError("Unexpected site, location, variable or units")
        if p["statistic_id"] != "00003":
            rejected["not_daily_mean"] += 1
            continue
        if p["approval_status"] != "Approved" or p.get("qualifier") not in (None, []):
            rejected["quality_flagged"] += 1
            continue
        day = date.fromisoformat(p["time"])
        v = float(p["value"]) * FT
        if not (1985 <= day.year <= 2015 and day not in days and isfinite(v)):
            raise ValueError("Repeated, out-of-period or invalid daily value")
        days[day] = v
    counts = Counter(day.year for day in days)
    if len({(day.year, day.month) for day in days}) != 31*12:
        raise ValueError("Not every calendar month is represented")
    span = (date(2016, 1, 1) - date(1985, 1, 1)).days
    return dict(records=len(rows), accepted=len(days), omitted=rejected, calendar_days=span,
                missing_or_rejected_days=span-len(days), years=len(counts),
                least_days_in_year=min(counts.values()), months=31*12,
                mean_depth_m=float(np.mean([days[t] for t in sorted(days)])),
                mean_depth_calendar_end_sensitivity_m=float(np.mean([
                    days[t] for t in sorted(days) if t <= date(2015, 1, 1)])))


def independent(data, i, j):
    import csv
    import io
    inventories = Counter()
    for archive, endings in [("Data_Subdomain.zip", ["_250_wl.csv"]),
                             ("PEST_Subdomain.zip", ["_250_opt.pst", "_250_opt_res.csv"])]:
        if base.sha(data/archive, "md5") != base.FILES[archive]:
            raise ValueError("Changed calibration archive")
        with ZipFile(data/archive) as z:
            for name in z.namelist():
                if not any(name.endswith(end) for end in endings):
                    continue
                if SITE[5:].encode() in z.read(name):
                    raise ValueError("Independent well ID appears in calibration archive")
                inventories[name.split("_250_")[-1]] += 1
            if archive == "Data_Subdomain.zip":
                with z.open(base.ID + "_250_wl.csv") as f:
                    for r in csv.DictReader(io.TextIOWrapper(f, encoding="latin1")):
                        if (int(r["row"]), int(r["col"])) == (i, j):
                            raise ValueError("Cell overlaps supplied calibration target")
    if len(inventories) != 3 or set(inventories.values()) != {75}:
        raise ValueError("Incomplete calibration sets")
    return dict(files_checked=inventories, site_id_overlap=False, supplied_cell_overlap=False)


def auxiliary(data, geometry):
    import pyogrio
    from pyproj import Transformer
    from shapely.geometry import Point
    folder = data / "glmap" / gl.DB
    gl.unpack(data / "GLHYMPS.zip", folder)
    crs = pyogrio.read_info(folder, layer=gl.LAYER)["crs"]
    x, y = Transformer.from_crs(4326, crs, always_xy=True).transform(*geometry["coordinates"])
    frame = pyogrio.read_dataframe(folder, layer=gl.LAYER, bbox=(x-1, y-1, x+1, y+1))
    hits = frame[frame.contains(Point(x, y))]
    if len(hits) != 1 or not hits.geometry.is_valid.all():
        raise ValueError("Ambiguous lithology at well")
    row = hits.iloc[0]
    logk = float(row[gl.FIELD])
    signature = [logk, row["Permeability_standard_deviation"], row["Porosity"]]
    if not np.allclose(signature, [-14.1, 1.5, 0.01]):
        raise ValueError("Recheck GLHYMPS Table 1 classification")
    return dict(polygon=row["IDENTITY_"], log10_k_m2=logk,
                conductivity_m_day=float(gl.conductivity(logk, gl.FIELD)),
                lithology="crystalline", hydraulic_match_verified=False,
                reason="regional crystalline unit does not resolve the shallow saprolite screen")


def main(data, work, output, fetch=False):
    from pyproj import Transformer
    if fetch:
        import requests
        work.mkdir(exist_ok=True, parents=True)
        for name, url in URLS.items():
            if not (work/name).exists():
                r = requests.get(url, timeout=(15, 90))
                r.raise_for_status()
                with (work/name).open("xb") as fp:
                    fp.write(r.content)
    if (base.sha(work/"screen.pdf") != PDF_SHA or
            base.sha(work/"metafile.xml", "md5") != "d6b1daf62edf40b2fa59dd89ec80c55a"):
        raise ValueError("Check screen and vertical datum documentation")
    case = work/"baseline"/"case"
    run = json.loads((work/"baseline"/"audit.json").read_bytes())
    head = case / (base.MODEL+".hds")
    if (run["case"] != base.ID or run["exit"] != 0 or not run["normal"] or run["fusion"]
            or run["head_sha256"] != base.sha(head)
            or run["inputs"] != {k: base.sha(case/k) for k in base.input_names()}):
        raise ValueError("Baseline not reproducible")
    site = json.loads((work/"site.json").read_bytes())
    geometry = site["geometry"]
    x, y = Transformer.from_crs(4326, gl.grid(case), always_xy=True).transform(*geometry["coordinates"])
    i, j = floor((1672785-y)/250), floor((x-644955)/250)
    if (i,j) != (909,2226):
        raise ValueError("Recheck georeferencing of NC-144")
    model = base.MODEL
    def cell(suffix):
        return float(np.loadtxt(case/(model+suffix), skiprows=i, max_rows=1)[j])
    if cell(".idomain") != 1:
        raise ValueError("Inactive cell")
    isolation = independent(data, i, j)
    datum = ElementTree.parse(work/"metafile.xml").findtext(".//altdatum")
    well = check_well(site, datum, cell(".bottoms"), cell(".top"))
    obs = daily(json.loads((work/"daily.nc.json").read_bytes()), geometry)
    aux = auxiliary(data, geometry)
    measured = well["land_m"] - obs["mean_depth_m"]
    simulated = float(base.read_head(head)[i, j])
    if not well["screen_bottom_m"] <= measured <= well["screen_top_m"] or not abs(simulated)<1e20:
        raise ValueError("Invalid head or check screen")
    error = simulated - measured
    evidence = dict(urls=URLS, sha256={k:base.sha(work/k) for k in URLS},
                    released_baseline_sha256=run["head_sha256"],
                    model=base.MODEL, row0=i, col0=j, calibration=isolation,
                    well=well, daily=obs, glhymps=aux, model_conductivity_m_day=cell("_1.hk"),
                    independent_wells=1, steady_state_cases=1, fusion_comparisons=0,
                    observed_head_m=measured, simulated_head_m=simulated, bias_m=error,
                    rmse_m=abs(error), discrepancy_percent=run["discrepancy_percent"],
                    sensitivity_bias_m=simulated-well["land_m"]+obs["mean_depth_calendar_end_sensitivity_m"])
    output.write_text(json.dumps(evidence, indent=2, allow_nan=False)+"\n", encoding="utf8", newline="\n")
    print(SITE, measured, simulated, error)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for argument in ("data", "work", "output"):
        cli.add_argument(argument, type=Path)
    cli.add_argument("--fetch", action="store_true")
    main(**vars(cli.parse_args()))
