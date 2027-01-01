"""Extend the frozen 2019 NAM validation from 35 to 50 distinct HUC8s."""
import argparse
import json
from pathlib import Path
import shutil

from swat_expand import check_frozen, ingest, row_binding
from swat_native import digest
from swat_round3 import OLD, rows, table

FOLLOW = OLD.parents[1] / "followup"
RAIN = "40a4d3de647d0af8c46c1f61d9e0a1b39cceffc3afd25f2fc3ab651153b491ca"


def select(previous, screened, eligible, target=50):
    """Enroll before simulation. There are no model scores in any selection file."""
    prior = {r["huc8"] for r in previous}
    gauges = {r["station_id"] for r in previous}
    queue = [r for r in screened if r["outcome"] == "selected"]
    lookup = {r["huc"]: r for r in eligible}
    if (len(prior) != len(previous) or len(gauges) != len(previous)
            or any(r["year"] != "2019" for r in previous)
            or not len(prior) < target <= len(prior | set(lookup))
            or len(queue) != len(eligible) or len(lookup) != len(queue)
            or {r["huc"] for r in queue} != set(lookup)):
        raise ValueError("Incomplete or duplicate enrollment frame")
    previous_pairs = {(r["huc8"], r["station_id"]) for r in previous}
    selected = []
    for entry in sorted(queue, key=lambda r: (int(r["zip_bytes"]), r["huc"])):
        h = entry["huc"]
        row = lookup[h]
        _, (site, _, _) = row_binding(row)
        if (site != entry["site"] or entry["eligible_days"] != row["eligible_days"]
                or not 120 <= int(row["eligible_days"]) <= 365
                or not abs(float(row["area_difference_pct"])) <= 10
                or not 0 <= float(row["gauge_to_flowline_m"]) <= 250
                or entry["external_recalls"] != "0" or row["external_recalls"] != "0"):
            raise ValueError("Different site, calendar or external inflow")
        if h in prior:
            if (h, site) not in previous_pairs:
                raise ValueError("Previous basin linked to another gauge")
            continue
        if site in gauges:
            raise ValueError("Duplicate gauge in the enrollment frame")
        gauges.add(site)
        selected.append(dict(row, order=str(len(selected) + 1)))
    return selected[:target - len(prior)]


def roster():
    previous = rows(OLD / "cases.csv") + rows(FOLLOW / "swat3/cases.csv") + rows(FOLLOW / "swat4/2019/cases.csv")
    selected = select(previous, rows(FOLLOW / "swat3/screening.csv"), rows(FOLLOW / "swat3/eligible.csv"))
    if len(selected) != 15:
        raise ValueError("Changed prior cohort")
    return selected


def setup(archive, work):
    """Copy only archived inputs. Lock gauges, dates, river reaches and project hashes."""
    selected = roster()
    source = work / "primary.csv"
    if source.exists() and rows(source) != selected:
        raise ValueError("Refusing to replace frozen selection")
    if digest(archive / "expand.parquet") != RAIN:
        raise ValueError("Wrong GHCN extraction")
    files = ["expand.parquet", "development_only.parquet", "usgs/batch/spatial.csv"]
    for r in selected:
        files.extend(["basins/" + r["huc"] + ".zip", "usgs/" + r["site"] + ".2019.csv",
                      "usgs/" + r["site"] + ".2019.reach.json"])
    for relative in files:
        dest = work / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copyfile(archive / relative, dest)
        if digest(archive / relative) != digest(dest):
            raise ValueError(f"Changed input {relative}")
    for r in selected:
        metadata = json.loads((work / "usgs" / (r["site"] + ".2019.reach.json")).read_bytes())
        if (metadata["eligible_days"] != int(r["eligible_days"]) or metadata["days_returned"] != 365
                or metadata["area_difference_pct"] != float(r["area_difference_pct"])
                or metadata["gauge_to_flowline_m"] != float(r["gauge_to_flowline_m"])):
            raise ValueError("USGS archive differs from the published screening frame")
    if not source.exists():
        table(source, selected)
    ingest(work, path=source, limit=len(selected))
    check_roster(work)
    table(work / "report/enrollment.csv",
          [json.loads((work / "expand/locked" / (r["huc"] + ".json")).read_bytes()) for r in selected])


def check_roster(work):
    selected = roster()
    locked = {p.stem for p in (work / "expand/locked").glob("*.json")}
    if (rows(work / "primary.csv") != selected or {r["huc"] for r in selected} != locked
            or digest(work / "expand.parquet") != RAIN):
        raise ValueError("Different frozen inputs")
    for row in selected:
        h, binding = row_binding(row)
        if check_frozen(work, h) != binding:
            raise ValueError("Changed frozen reach")
    return selected


def expansion():
    cases = rows(FOLLOW / "swat3/cases.csv") + rows(FOLLOW / "swat4/2019/cases.csv")
    return [{k: r[v] for k, v in (("huc", "huc8"), ("site", "station_id"), ("channel", "channel"),
                                ("comid", "comid"), ("eligible_days", "eligible_days"))}
            for r in cases] + roster()


def calibration(archive, cache, out, *, fetch=False):
    """Cross-check USGS evidence in the published NAM calibration period, never used as targets."""
    from swat8_calib import observations, download, inspect

    projects = {r["huc"]: r for r in rows(FOLLOW / "swat8calib/projects.csv")}
    bindings = expansion()
    stations = [r["site"] for r in bindings]
    if fetch:
        download(stations, cache)
    records = observations(cache, stations)
    checks = []
    for row in bindings:
        h, site = row["huc"], row["site"]
        p = archive / "basins" / (h + ".zip")
        meta = json.loads((archive / "usgs" / (site + ".2019.reach.json")).read_bytes())
        manifest = archive / "usgs" / (site + ".manifest.json")
        identity = json.loads(manifest.read_bytes())
        if (digest(p) != meta["sha256"][p.name] or digest(manifest) != meta["sha256"][manifest.name]
                or identity["station_id"] != site or meta["station_id"] != site or meta["huc8"] != h
                or str(meta["comid"]) != row["comid"] or str(meta["channel"]) != row["channel"]
                or meta["eligible_days"] != int(row["eligible_days"]) or meta["external_recalls"]):
            raise ValueError("Changed USGS site, archive or river reach")
        entry = inspect(p, dict(station_id=site, **row))
        if any(str(entry[key]) != value for key, value in projects[h].items()):
            raise ValueError("Changed calibration archive")
        values = records[site]
        if {v[0] for v in values.values()} != {identity["series"]}:
            raise ValueError("2018 records and the 2019 station do not share a time series")
        checks.append(dict(**entry, series_id=identity["series"], series_begin=values[min(values)][1],
                           finite_days=len(values), approved=sum(v[2] for v in values.values()),
                           approved_without_qualifier=sum(v[2] and v[3] for v in values.values()),
                           longitude=meta["gauge_lon"], latitude=meta["gauge_lat"],
                           records_sha256=digest(cache / "daily2018.json"),
                           series_sha256=digest(cache / "metadata.json")))
    table(out / "calibration.csv", checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="The swat3 screening workspace")
    parser.add_argument("work", type=Path)
    parser.add_argument("--probe", type=Path, help="Audit 2018 records in a separate cache")
    parser.add_argument("--fetch", action="store_true", help="Download the USGS probe into a new cache")
    args = parser.parse_args()
    if args.probe:
        calibration(args.archive, args.probe, args.work / "report", fetch=args.fetch)
    elif args.fetch:
        parser.error("--fetch requires --probe")
    else:
        setup(args.archive, args.work)
