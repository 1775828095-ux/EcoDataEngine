"""Bind a USGS gauge to one NAM SWAT+ channel via USGS NLDI and cha.key.

The gauge's NLDI ID determines the reach, not fit to an observed hydrograph.
This first set only admits projects without upstream external recall inputs.
"""
from __future__ import annotations

import argparse
import csv
from datetime import date
from hashlib import sha256
import json
from math import cos, hypot, isfinite, radians
from pathlib import Path
import re
from urllib.request import urlopen
from zipfile import ZipFile

NLDI = "https://api.water.usgs.gov/nldi/linked-data/"
MI2_TO_HA = 1609.344**2 / 10_000


def distance_m(lon, lat, line):
    """Local tangent-plane distance to the nearest segment of a short reach."""
    points = [(radians(x - lon) * 6371000 * cos(radians(lat)),
               radians(y - lat) * 6371000) for x, y in line]
    if len(points) < 2 or not all(isfinite(x) and isfinite(y) for x, y in points):
        raise ValueError("Missing or invalid reach geometry")
    distances = []
    for (x, y), (x1, y1) in zip(points, points[1:]):
        dx, dy = x1 - x, y1 - y
        t = max(0, min(1, -(x * dx + y * dy) / (dx * dx + dy * dy or 1)))
        distances.append(hypot(x + dx * t, y + dy * t))
    return min(distances)


def _rows(archive, member):
    if archive.namelist().count(member) != 1:
        raise ValueError(f"Missing or duplicate {member}")
    return [s.split() for s in archive.read(member).decode("latin1").splitlines()[2:] if s.strip()]


def match_channel(archive, site, point, flowline):
    p = point["properties"]
    comid = str(p["comid"])
    huc = site["huc"][:8]
    if (p["identifier"] != "USGS-" + site["station_id"] or p["source"] != "nwissite"
            or p["reachcode"][:8] != huc or flowline["properties"]["source"] != "comid"
            or str(flowline["properties"]["comid"]) != comid
            or flowline["geometry"]["type"] != "LineString"):
        raise ValueError("NLDI/HUC/flowline mismatch")
    keys = [r for r in _rows(archive, "cha.key") if r[2] == comid]
    if len(keys) != 1 or keys[0][3] != "lcha" or keys[0][4][:8] != huc:
        raise ValueError("COMID not uniquely bound to a project channel")
    key = keys[0]
    reaches = [r for r in _rows(archive, "chandeg.con") if r[0] == key[0]]
    if (len(reaches) != 1 or reaches[0][1] != key[1] or reaches[0][7] != key[0]
            or reaches[0][8] != key[4] or float(reaches[0][3]) != float(key[8])):
        raise ValueError("Channel identity, area or weather assignment differs from cha.key")
    sources = _rows(archive, "recall.con")
    assignments = _rows(archive, "recall.rec")
    if (not sources or len(sources) != len(assignments)
            or not all(r[1].startswith("ps_" + huc) and r[2] == "3" for r in assignments)
            or sorted((r[7], r[1]) for r in sources) != sorted((r[0], r[1]) for r in assignments)):
        raise ValueError("Unverified upstream input or nonlocal recall. Review separately.")
    observed = site["drainage_area_mi2"] * MI2_TO_HA
    modeled = float(key[8])
    if not all(isfinite(a) and a > 0 for a in (observed, modeled)):
        raise ValueError("Missing drainage area")
    lon, lat = site["longitude"], site["latitude"]
    return dict(
        station_id=site["station_id"], huc8=huc, channel=int(key[0]), name=key[1],
        comid=comid, reachcode=p["reachcode"], station_huc12=site["huc"], project_huc12=key[4],
        huc12_differs=site["huc"] != key[4], channel_key_tail=key[10:],
        local_point_sources=len(sources), external_recalls=0, drainage_ha=observed,
        channel_ha=modeled, area_difference_pct=100 * (modeled / observed - 1),
        gauge_lon=lon, gauge_lat=lat, nldi_station_xy=point["geometry"]["coordinates"],
        gauge_to_flowline_m=distance_m(lon, lat, flowline["geometry"]["coordinates"]),
        gauge_to_index_m=distance_m(lon, lat, [point["geometry"]["coordinates"]] * 2),
        target="Gauge-associated channel outlet. Not necessarily the whole HUC8 outlet.")


def _feature(path, url, offline):
    if not path.exists() and not offline:
        with urlopen(url, timeout=60) as response:
            raw = response.read()
        json.loads(raw)
        path.write_bytes(raw)
    [feature] = json.loads(path.read_bytes())["features"]
    return feature


def bind(work: Path, basins: Path, station: str, year: int, offline=False):
    if not re.fullmatch(r"[0-9]{8,15}", station):
        raise ValueError("Use the complete USGS site number")
    meta_path = work / f"{station}.manifest.json"
    site = json.loads(meta_path.read_bytes())
    if site["station_id"] != station or not re.fullmatch(r"[0-9]{12}", site["huc"]):
        raise ValueError("Invalid station manifest")
    for name in (f"{station}.csv", f"{station}.geojson", f"{station}.station.geojson"):
        if sha256((work / name).read_bytes()).hexdigest() != site["sha256"][name]:
            raise ValueError("Snapshot changed since USGS normalization")
    point_path = work / f"{station}.nldi.json"
    url = NLDI + "nwissite/USGS-" + station
    point = _feature(point_path, url, offline)
    flow_path = work / f"{station}.flowline.json"
    flow_url = NLDI + "comid/" + str(int(point["properties"]["comid"])) + "?f=json"
    geometry = _feature(flow_path, flow_url, offline)
    project = basins / (site["huc"][:8] + ".zip")
    with ZipFile(project) as archive:
        evidence = match_channel(archive, site, point, geometry)
    with (work / f"{station}.csv").open(encoding="utf8") as f:
        rows = [r for r in csv.DictReader(f) if date.fromisoformat(r["date"]).year == year]
    if not rows or not any(r["eligible"] == "1" for r in rows):
        raise ValueError("No qualified observations for this year")
    selection = work / f"{station}.{year}.csv"
    with selection.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    evidence.update(year=year, station_url=url, reach_url=flow_url,
                    days_returned=len(rows), eligible_days=sum(r["eligible"] == "1" for r in rows),
                    missing_days=(date(year + 1, 1, 1) - date(year, 1, 1)).days - len(rows),
                    sha256={p.name: sha256(p.read_bytes()).hexdigest()
                            for p in (meta_path, point_path, flow_path, project, selection)})
    (work / f"{station}.{year}.reach.json").write_text(
        json.dumps(evidence, indent=2) + "\n", encoding="utf8")
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--basins", type=Path, required=True)
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("sites", nargs="+")
    args = parser.parse_args()
    for site in args.sites:
        result = bind(args.work, args.basins, site, args.year, args.offline)
        print(site, result["huc8"], result["comid"], result["channel"], result["eligible_days"])
