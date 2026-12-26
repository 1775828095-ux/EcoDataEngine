"""Prepare USGS daily discharge holdouts without consulting any model predictions.

Run once per output directory for one frozen date window. Keep downloaded files
out of git. Monitoring point and drainage area must still be checked against
the actual SWAT+ upstream network before using a series as a target.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import date
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from urllib.parse import urlencode
from urllib.request import urlopen

API = "https://api.waterdata.usgs.gov/ogcapi/v1/collections/"
CFS_TO_CMS = 0.3048**3
MAX_DAYS = 10_000  # one station, one daily series, one page


def daily_url(site: str, start: date, end: date) -> str:
    return daily_group_url((site,), start, end)


def daily_group_url(sites, start: date, end: date) -> str:
    """Bound a combined daily query to a single page, preserving station order."""
    if (not sites or len(sites) != len(set(sites))
            or any(not re.fullmatch(r"[0-9]{8,15}", site) for site in sites)):
        raise ValueError("Use the complete USGS site number, including leading zeros")
    if not 1 <= ((end - start).days + 1) * len(sites) <= MAX_DAYS:
        raise ValueError("Require 1–10000 station days per snapshot")
    return API + "daily/items?" + urlencode(dict(
        f="json", monitoring_location_id=",".join("USGS-" + s for s in sites), parameter_code="00060",
        statistic_id="00003", datetime=f"{start}/{end}", limit=MAX_DAYS), safe=",")


def normalize(raw: dict, location: dict, site: str, start: date, end: date, *, requested=None) -> tuple[list, dict]:
    requested = (site,) if requested is None else requested
    url = daily_group_url(requested, start, end)
    allowed = {"USGS-" + s for s in requested}
    if site not in requested:
        raise ValueError("Station outside daily request")
    info = location["properties"]
    if (location["id"] != "USGS-" + site or info["monitoring_location_number"] != site
            or info["agency_code"] != "USGS" or info["site_type_code"] != "ST"):
        raise ValueError("Station mismatch or not a USGS stream")
    if any(link.get("rel") == "next" for link in raw["links"]):
        raise ValueError("Incomplete or ambiguous daily request")
    if url not in [link["href"] for link in raw["links"] if link.get("rel") == "self"]:
        raise ValueError("Archive request differs from the frozen station/date window")
    if not raw["features"] or raw["numberReturned"] != len(raw["features"]):
        raise ValueError("Empty or incomplete daily response")
    rows, series = {}, set()
    lon, lat = location["geometry"]["coordinates"]
    for feature in raw["features"]:
        d = feature["properties"]
        if (d["monitoring_location_id"] not in allowed or d["parameter_code"] != "00060"
                or d["statistic_id"] != "00003" or d["unit_of_measure"] != "ft^3/s"):
            raise ValueError("Station, coordinates, parameter, statistic or unit mismatch")
        if d["monitoring_location_id"] != "USGS-" + site:
            continue
        if feature["geometry"]["coordinates"] != [lon, lat]:
            raise ValueError("Coordinates differ from station")
        when = date.fromisoformat(d["time"])
        if when in rows or not start <= when <= end:
            raise ValueError("Duplicate or out-of-window local day")
        series.add(d["time_series_id"])
        if len(series) > 1 or not d["time_series_id"]:
            raise ValueError("Ambiguous discharge series")
        flags = d["qualifier"] if d["qualifier"] is not None else []
        if not isinstance(flags, list):
            raise ValueError("Unknown qualifier format")
        value = float(d["value"]) if d["value"] is not None else float("nan")
        valid = isfinite(value) and value >= 0
        approved = d["approval_status"] == "Approved"
        rows[when] = dict(station_id=site, date=when.isoformat(),
                          flow_m3s=value * CFS_TO_CMS if valid else "", unit="m3/s",
                          approval_status=d["approval_status"], qualifier="|".join(flags),
                          eligible=int(valid and approved and not flags))
    if not rows:
        raise ValueError("No records for station")
    summary = dict(
        station_id=site, name=info["monitoring_location_name"], huc=info["hydrologic_unit_code"],
        longitude=lon, latitude=lat, drainage_area_mi2=info["drainage_area"],
        time_zone=info["time_zone_abbreviation"], calendar="USGS local standard date",
        source_unit="ft^3/s", output_unit="m3/s", multiplier=CFS_TO_CMS,
        source=url, series=next(iter(series)), start=str(start), end=str(end),
        absent_days=(end - start).days + 1 - len(rows), observed_days=len(rows),
        eligible_days=sum(row["eligible"] for row in rows.values()),
        flags=dict(Counter(row["qualifier"] for row in rows.values())),
        rule="Approved, finite nonnegative daily mean, no qualifiers. Never fill missing days.",
    )
    return [rows[key] for key in sorted(rows)], summary


def fetch(work: Path, site: str, start: date, end: date, offline: bool = False) -> dict:
    daily = daily_url(site, start, end)
    station = API + f"monitoring-locations/items/USGS-{site}?f=json"
    work.mkdir(parents=True, exist_ok=True)

    def load(name, url):
        path = work / name
        if not path.exists() and not offline:
            with urlopen(url, timeout=90) as response:
                content = response.read()
            json.loads(content)
            path.write_bytes(content)
        return json.loads(path.read_bytes())

    data_name = f"{site}.geojson"
    meta_name = f"{site}.station.geojson"
    data = load(data_name, daily)
    info = load(meta_name, station)
    rows, manifest = normalize(data, info, site, start, end)
    csv_name = f"{site}.csv"
    with (work / csv_name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    manifest["location_source"] = station
    manifest["sha256"] = {f: sha256((work / f).read_bytes()).hexdigest()
                          for f in (meta_name, data_name, csv_name)}
    (work / f"{site}.manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("sites", nargs="+")
    args = parser.parse_args()
    for site in args.sites:
        result = fetch(args.work, site, args.start, args.end, args.offline)
        print(site, result["huc"][:8], result["eligible_days"], result["absent_days"], flush=True)
