"""Freeze one USGS discharge holdout per new NAM HUC8, without model predictions.

Use --work <root> containing basins/*.zip. The existing six pilots are excluded.
Require local point sources only, a unique NLDI channel, area within 10 percent,
and at most 250 m from the gauge to the flowline. Keep the full 2019 calendar
including flagged days. Rank stations with at least 120 eligible days by most
eligible days, smallest absolute area difference, then lowest station number.

USGS responses and immutable decisions live under usgs/. The batch/ directory
contains spatial.csv for complete spatial screens, status.csv for basin outcomes,
candidates.csv for station checks and selected.csv for final assignments. A
failed request leaves that basin pending and returns exit code 2. Rerun with the
same work directory to complete a partial download. A changed frozen selection
requires a separate work directory.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import date
from functools import lru_cache
from hashlib import file_digest, sha256
from http.client import HTTPException
from io import StringIO
import json
from math import isfinite
from pathlib import Path
import re
import time
from urllib.error import HTTPError
from urllib.parse import quote, urlsplit
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

if __package__:
    from . import usgs_discharge as discharge, usgs_reach as reach
else:
    import usgs_discharge as discharge
    import usgs_reach as reach

PILOTS = {"07110005", "07110006", "07110008", "07010207", "07020002", "07020003"}
START, END = date(2019, 1, 1), date(2019, 12, 31)
MIN_DAYS, MAX_AREA_PCT, MAX_DISTANCE_M = 120, 10, 250
FIELDS = ("huc", "site", "comid", "channel", "eligible_days", "area_difference_pct",
          "gauge_to_flowline_m", "external_recalls")
ERRORS = (OSError, ValueError, TypeError, KeyError, IndexError, BadZipFile, HTTPException)
RETRY_AT = {}


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def freeze(path, content):
    """Never replace raw USGS records or a previous selection."""
    try:
        with path.open("xb") as f:
            f.write(content)
    except FileExistsError:
        if path.read_bytes() != content:
            raise ValueError(f"Frozen snapshot differs: {path.name}")


def request(path, url, offline):
    if path.exists() or offline:
        return json.loads(path.read_bytes())
    host = urlsplit(url).netloc
    for attempt in range(3):
        if time.monotonic() < RETRY_AT.get(host, 0):
            raise OSError(f"USGS rate limit at {host}. Retry after the current cooldown.")
        try:
            with urlopen(url, timeout=60) as response:
                raw = response.read()
            break
        except (OSError, HTTPException) as exc:
            if isinstance(exc, HTTPError) and exc.code == 429:
                seconds = exc.headers.get("Retry-After", "60")
                RETRY_AT[host] = time.monotonic() + (int(seconds) if seconds.isdigit() else 60)
                raise
            if attempt == 2 or (isinstance(exc, HTTPError) and exc.code not in (500, 502, 503, 504)):
                raise
            time.sleep(2 ** (attempt + 1))
    result = json.loads(raw)
    if url.startswith(discharge.API):
        complete_page(result, url)
    elif not isinstance(result.get("features"), list):
        raise ValueError("Invalid NLDI response")
    freeze(path, raw)
    return result


def complete_page(data, url):
    # Page sizes exceed the regional inventories. Fail closed if that changes.
    if (data["numberReturned"] != len(data["features"])
            or any(link["rel"] == "next" for link in data["links"])
            or url not in [link["href"] for link in data["links"] if link["rel"] == "self"]):
        raise ValueError("Incomplete or wrong USGS page")
    return data["features"]


@lru_cache(maxsize=20)
def inventory(cache, prefix, offline):
    """Get all stream stations with area, then daily discharge series in batches of 100."""
    expr = f"hydrologic_unit_code LIKE '{prefix}%' AND site_type_code = 'ST' AND drainage_area > 0"
    url = discharge.API + "monitoring-locations/items?f=json&limit=10000&filter=" + quote(expr)
    path = cache / f"stations-{prefix}.json"
    records = complete_page(request(path, url, offline), url)
    sources = {path.name: digest(path)}
    stations = {}
    for rec in records:
        info = rec["properties"]
        if info["agency_code"] != "USGS":
            continue
        key = rec["id"]
        if (not re.fullmatch("USGS-[0-9]{8,15}", key) or key in stations
                or info["monitoring_location_number"] != key[5:] or info["site_type_code"] != "ST"
                or not info["hydrologic_unit_code"].startswith(prefix)
                or not (0 < info["drainage_area"] < float("inf"))):
            raise ValueError("Invalid regional station inventory")
        stations[key] = rec

    ids = sorted(stations)
    series = defaultdict(set)
    for i in range(0, len(ids), 100):
        group = ids[i:i+100]
        url = (discharge.API + "time-series-metadata/items?f=json&limit=10000&monitoring_location_id="
               + ",".join(group) + "&parameter_code=00060&statistic_id=00003")
        path = cache / f"series-{prefix}-{i//100:03}.json"
        data = complete_page(request(path, url, offline), url)
        sources[path.name] = digest(path)
        for rec in data:
            props = rec["properties"]
            key = props["monitoring_location_id"]
            if (key not in group or props["parameter_code"] != "00060" or props["statistic_id"] != "00003"
                    or props["computation_period_identifier"] != "Daily"
                    or props["unit_of_measure"] != "ft^3/s" or not rec["id"]):
                raise ValueError("Wrong daily series metadata")
            # Null dates do not rule out 2019. Check the actual records in that case.
            if props["begin"] and date.fromisoformat(props["begin"][:10]) > END:
                continue
            if props["end"] and date.fromisoformat(props["end"][:10]) < START:
                continue
            series[key].add(rec["id"])
    groups = defaultdict(list)
    for key in sorted(series):
        station = stations[key]
        huc = station["properties"]["hydrologic_unit_code"][:8]
        groups[huc].append((station, series[key]))
    return groups, sources


def external_inputs(archive, huc):
    assignments = reach._rows(archive, "recall.rec")
    sources = reach._rows(archive, "recall.con")
    if (not sources or sorted((r[7], r[1]) for r in sources)
            != sorted((r[0], r[1]) for r in assignments)):
        raise ValueError("Unverified recall assignments")
    return [r[1] for r in assignments if not r[1].startswith("ps_" + huc) or r[2] != "3"]


def assess(work, archive, huc, station, offline):
    """Filter spatial mismatches before downloading individual daily observations."""
    props = station["properties"]
    site = props["monitoring_location_number"]
    row = dict(huc=huc, site=site, external_recalls=0)
    code = props["hydrologic_unit_code"]
    if not re.fullmatch(huc + "[0-9]{4}", code):
        return dict(row, status="missing_huc12")
    point_url = reach.NLDI + "nwissite/USGS-" + site
    points = request(work / f"{site}.nldi.json", point_url, offline)["features"]
    if len(points) != 1 or not points[0]["properties"].get("comid"):
        return dict(row, status="no_unique_nldi_reach")
    point = points[0]
    comid = int(point["properties"]["comid"])
    row["comid"] = comid
    if (point["properties"]["source"] != "nwissite"
            or point["properties"]["identifier"] != "USGS-" + site):
        raise ValueError("Wrong NLDI station")
    if not (point["properties"].get("reachcode") or "").startswith(huc):
        return dict(row, status="different_reach_huc")
    keys = [r for r in reach._rows(archive, "cha.key") if r[2] == str(comid)]
    if len(keys) != 1 or keys[0][3] != "lcha" or keys[0][4][:8] != huc:
        return dict(row, status="no_unique_project_channel")
    flow_url = reach.NLDI + f"comid/{comid}?f=json"
    line, = request(work / f"{site}.flowline.json", flow_url, offline)["features"]
    lon, lat = station["geometry"]["coordinates"]
    metadata = dict(station_id=site, longitude=lon, latitude=lat, huc=code,
                    drainage_area_mi2=props["drainage_area"])
    result = reach.match_channel(archive, metadata, point, line)
    row.update({k: result[k] for k in ("channel", "area_difference_pct", "gauge_to_flowline_m")})
    if not all(isfinite(row[k]) for k in ("area_difference_pct", "gauge_to_flowline_m")):
        raise ValueError("Invalid spatial metadata")
    if abs(row["area_difference_pct"]) > MAX_AREA_PCT:
        return dict(row, status="area_mismatch")
    if row["gauge_to_flowline_m"] > MAX_DISTANCE_M:
        return dict(row, status="too_far")

    return dict(row, status="spatial")


def screen(work, project, offline, catalog_failures=None):
    huc = project.stem
    result = dict(huc=huc, status="pending", candidates=[], reason="", external_recalls=0)
    if huc in PILOTS:
        return dict(result, status="prior_pilot")
    try:
        with ZipFile(project) as archive:
            foreign = external_inputs(archive, huc)
            if foreign:
                return dict(result, status="nonlocal_input", external_recalls=len(foreign),
                            reason="|".join(foreign))
            if catalog_failures and huc[:4] in catalog_failures:
                return dict(result, reason=catalog_failures[huc[:4]])
            catalog, hashes = inventory(work / "batch", huc[:4], offline)
            result["inventory"] = hashes
            for station, _ in catalog[huc]:
                try:
                    row = assess(work, archive, huc, station, offline)
                except ERRORS as exc:
                    row = dict(huc=huc, site=station["id"][5:], status="pending", reason=str(exc))
                result["candidates"].append(row)
        if any(r["status"] == "pending" for r in result["candidates"]):
            result["reason"] = "incomplete_spatial_screen"
        elif any(r["status"] == "spatial" for r in result["candidates"]):
            result["status"] = "spatial"
        else:
            result["status"] = "no_spatial_match" if result["candidates"] else "no_series"
    except ERRORS as exc:
        result["reason"] = str(exc)
    return result


def csv_bytes(rows, fields):
    text = StringIO()
    writer = csv.DictWriter(text, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue().encode("utf8")


def report(path, rows, fields, scope=None):
    if scope and path.exists():
        with path.open(encoding="utf8", newline="") as f:
            old = [r for r in csv.DictReader(f) if r["huc"] not in scope]
        rows = sorted([*old, *rows], key=lambda row: (row["huc"], row.get("site", "")))
    data = csv_bytes(rows, fields)
    if path.exists() and path.read_bytes() == data:
        return
    temp = path.with_suffix(".tmp")
    temp.write_bytes(data)
    temp.replace(path)


def spatial_report(cache, results, scope=None):
    rows = (row for r in results if r["status"] == "spatial"
            for row in r["candidates"] if row["status"] == "spatial")
    report(cache / "spatial.csv", rows, FIELDS[:4], scope)


def choose(rows):
    if any(r["status"] in {"pending", "spatial"} for r in rows):
        return None
    return min((r for r in rows if r["status"] == "qualified"), default=None,
               key=lambda r: (-r["eligible_days"], abs(r["area_difference_pct"]), r["site"]))


def daily_groups(work, sites):
    """Reuse original one-site snapshots. Combine uncached station days per HUC."""
    fresh = []
    for site in sorted(sites):
        path = work / f"{site}.geojson"
        if path.exists():
            data = json.loads(path.read_bytes())
            links = [link["href"] for link in data["links"] if link["rel"] == "self"]
            if links == [discharge.daily_url(site, START, END)]:
                yield [site], path
                continue
        fresh.append(site)
    for start in range(0, len(fresh), 20):
        names = fresh[start:start+20]
        # Avoid excessively long paths for stations with 15-digit identifiers.
        key = "-".join(names)
        if len(key) > 115:
            key = names[0] + "-" + sha256(key.encode("ascii")).hexdigest()
        path = work / "batch" / ("daily-" + key + ".json")
        yield names, path


def daily_records(group, path, catalog, rows, offline):
    """Validate the complete page before pairing any member with its station."""
    url = discharge.daily_group_url(group, START, END)
    data = request(path, url, offline)
    features = complete_page(data, url)
    present = {r["properties"]["monitoring_location_id"] for r in features}
    if not present <= {"USGS-" + site for site in group}:
        raise ValueError("Unexpected station on daily page")
    snapshots = {}
    for site in group:
        row = rows[site]
        if "USGS-" + site not in present:
            row.update(status="no_daily_records", eligible_days=0)
            continue
        station, series = catalog[site]
        records, meta = discharge.normalize(data, station, site, START, END, requested=group)
        if meta["series"] not in series:
            raise ValueError("Daily observations differ from the regional series inventory")
        row["eligible_days"] = meta["eligible_days"]
        if meta["absent_days"]:
            row["status"] = "incomplete_calendar"
        elif row["eligible_days"] < MIN_DAYS:
            row["status"] = "too_few_eligible_days"
        else:
            row["status"] = "qualified"
            snapshots[site] = (path, station, records, meta)
    return snapshots


def publish(work, winner, snapshot):
    """Write only the selected gauge in the format expected by swat_results."""
    path, station, records, meta = snapshot
    site = winner["site"]
    raw = work / f"{site}.geojson"
    loc = work / f"{site}.station.geojson"
    table = work / f"{site}.csv"
    manifest = work / f"{site}.manifest.json"
    freeze(raw, path.read_bytes())
    if not loc.exists():
        freeze(loc, json.dumps(station, ensure_ascii=False).encode("utf8"))
    existing = json.loads(loc.read_bytes())
    for key in ("id", "geometry"):
        if existing[key] != station[key]:
            raise ValueError("Station snapshot mismatch")
    for key in ("hydrologic_unit_code", "drainage_area", "monitoring_location_number", "agency_code"):
        if existing["properties"][key] != station["properties"][key]:
            raise ValueError("Station metadata mismatch")
    freeze(table, csv_bytes(records, list(records[0])))
    hashes = {p.name: digest(p) for p in (raw, loc, table)}
    if manifest.exists():
        old = json.loads(manifest.read_bytes())
        if old["sha256"] != hashes or any(old[key] != value for key, value in meta.items()):
            raise ValueError("Existing station manifest differs from normalization")
    else:
        inventory_file = work / "batch" / ("stations-" + winner["huc"][:4] + ".json")
        links = json.loads(inventory_file.read_bytes())["links"]
        source, = [link["href"] for link in links if link["rel"] == "self"]
        meta.update(sha256=hashes, location_source=source, location_inventory_sha256=digest(inventory_file))
        freeze(manifest, (json.dumps(meta, indent=2, ensure_ascii=False) + "\n").encode("utf8"))

    project_dir = work.parent / "basins"
    bound = work / f"{site}.2019.reach.json"
    annual = work / f"{site}.2019.csv"
    if not bound.exists() and not annual.exists():
        reach.bind(work, project_dir, site, 2019, offline=True)
    record = json.loads(bound.read_bytes())
    project = project_dir / (winner["huc"] + ".zip")
    files = [project, manifest, work / f"{site}.nldi.json", work / f"{site}.flowline.json", annual]
    if (record["sha256"] != {p.name: digest(p) for p in files}
            or annual.read_bytes() != table.read_bytes()
            or record["station_id"] != site or record["huc8"] != winner["huc"]
            or record["year"] != 2019 or int(record["comid"]) != winner["comid"]
            or any(record[k] != winner[k] for k in FIELDS[3:])):
        raise ValueError("Published reach or station differs from the screening record")
    return digest(bound)


def finish(work, result, offline):
    if result["status"] != "spatial":
        return
    huc = result["huc"]
    applicable = {r["site"]: r for r in result["candidates"] if r["status"] == "spatial"}
    snapshots = {}
    result["status"] = "pending"
    try:
        catalog = {station["id"][5:]: (station, series)
                   for station, series in inventory(work / "batch", huc[:4], offline)[0][huc]}
        for group, path in daily_groups(work, applicable):
            try:
                snapshots.update(daily_records(group, path, catalog, applicable, offline))
            except ERRORS as exc:
                for site in group:
                    applicable[site].update(status="pending", reason=str(exc))
        if any(r["status"] == "pending" for r in applicable.values()):
            result["reason"] = "incomplete_daily_screen"
            return
        winner = choose(result["candidates"])
        if winner is None:
            result["status"] = "no_qualified_calendar"
            return
        fingerprint = publish(work, winner, snapshots[winner["site"]])
        evidence = dict(huc=huc, selection=winner, candidates=result["candidates"],
                        inventory_sha256=result["inventory"], reach_sha256=fingerprint)
        freeze(work / "batch" / f"{huc}.selection.json",
               (json.dumps(evidence, sort_keys=True, indent=2) + "\n").encode("utf8"))
        winner["status"] = "selected"
        result["status"] = "selected"
        print("selected", *(winner[k] for k in FIELDS), flush=True)
    except ERRORS as exc:
        result["reason"] = str(exc)


def run(root, hucs=None, offline=False, cached_daily=False, spatial_only=False):
    work = root / "usgs"
    cache = work / "batch"
    cache.mkdir(parents=True, exist_ok=True)
    projects = sorted((root / "basins").glob("07??????.zip"))
    if hucs is not None:
        projects = [p for p in projects if p.stem in hucs]
        missing = set(hucs) - {p.stem for p in projects}
        if missing:
            raise ValueError(f"Missing projects: {sorted(missing)}")
    if not projects or any(not re.fullmatch("07[0-9]{6}", p.stem) for p in projects):
        raise ValueError("Expected NAM region 07 HUC8 project ZIPs")
    inventory.cache_clear()
    # Request each HUC4 listing once, then parallelize the independent HUC8 checks.
    failures = {}
    for prefix in sorted({p.stem[:4] for p in projects if p.stem not in PILOTS}):
        try:
            inventory(cache, prefix, offline)
        except ERRORS as exc:
            failures[prefix] = "incomplete_inventory: " + str(exc)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda p: screen(work, p, offline, failures), projects))
    spatial_report(cache, results, hucs)
    if not spatial_only:
        for result in results:
            finish(work, result, offline or cached_daily)
        rows = [row for result in results for row in result["candidates"]]
        report(cache / "selected.csv", [row for row in rows if row["status"] == "selected"], FIELDS, hucs)
        report(cache / "candidates.csv", rows, (*FIELDS, "status", "reason"), hucs)
    filename = "spatial_status.csv" if spatial_only else "status.csv"
    report(cache / filename, results, ("huc", "status", "reason", "external_recalls"), hucs)
    pending = [r["huc"] for r in results if r["status"] == "pending"]
    if pending:
        print("Incomplete screening:", ", ".join(pending), flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--huc", nargs="+", help="Update only these HUC8s, preserving other table rows")
    parser.add_argument("--offline", action="store_true", help="Use only frozen USGS snapshots")
    parser.add_argument("--spatial-only", action="store_true", help="Check geometry before acquiring daily data")
    parser.add_argument("--cached-daily", action="store_true", help="Allow new geometry, keep daily data offline")
    args = parser.parse_args()
    result = run(args.work, args.huc, args.offline, args.cached_daily, args.spatial_only)
    if any(r["status"] == "pending" for r in result):
        raise SystemExit(2)
