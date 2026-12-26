"""Verify the expanded USGS roster against its immutable locks and export the screening ledger."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import timedelta
import json
from pathlib import Path

if __package__:
    from . import usgs_batch as batch
else:
    import usgs_batch as batch


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def index_by_huc(rows):
    indexed = {r["huc"]: r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate basin")
    return indexed


def check_lock(root, lock, selected, candidates, rain_sha):
    """Recompute station ranking and verify the selected observations, project and reach."""
    huc, site = lock["huc"], lock["site"]
    work, base = root / "usgs", root / "expand"
    path = work / f"{site}.2019.reach.json"
    record = json.loads(path.read_bytes())
    decision = json.loads((work / "batch" / f"{huc}.selection.json").read_bytes())
    requests = base / "requests" / (huc + ".json")
    binding = [site, lock["comid"], lock["channel"]]
    winner = batch.choose(decision["candidates"])
    if (not winner or winner != decision["selection"] or decision["huc"] != huc
            or any(str(winner[k]) != selected[k] for k in batch.FIELDS)
            or any(str(lock[k]) != selected[k] for k in ("huc", "site", "comid", "channel", "eligible_days"))
            or binding not in json.loads(requests.read_bytes())
            or lock["requests_sha256"] != batch.digest(requests)
            or lock["rain_sha256"] != rain_sha
            or lock["reach_sha256"] != batch.digest(path)
            or lock["reach_sha256"] != decision["reach_sha256"]):
        raise ValueError(f"Selection or lock changed for {huc}")
    archived = [{k: str(r.get(k, "")) for k in (*batch.FIELDS, "status")} for r in decision["candidates"]]
    current = [{k: r[k] for k in (*batch.FIELDS, "status")} for r in candidates]
    for r in archived:
        if r["site"] == site:
            r["status"] = "selected"
    if archived != current:
        raise ValueError(f"Candidate review changed for {huc}")
    if ([record["station_id"], int(record["comid"]), record["channel"]] != binding
            or record["huc8"] != huc or record["year"] != 2019 or record["external_recalls"] != 0
            or record["eligible_days"] != lock["eligible_days"]
            or record["eligible_days"] < batch.MIN_DAYS
            or not abs(record["area_difference_pct"]) <= batch.MAX_AREA_PCT
            or not 0 <= record["gauge_to_flowline_m"] <= batch.MAX_DISTANCE_M):
        raise ValueError(f"Invalid reach for {huc}")
    project = root / "basins" / f"{huc}.zip"
    table = work / f"{site}.2019.csv"
    manifest = work / f"{site}.manifest.json"
    observed = read_table(table)
    if (len(observed) != 365 or any(r["station_id"] != site or r["unit"] != "m3/s"
            or r["date"] != str(batch.START + timedelta(days=i)) for i, r in enumerate(observed))
            or sum(r["eligible"] == "1" for r in observed) != lock["eligible_days"]
            or lock["archive_sha256"] != record["sha256"][project.name]):
        raise ValueError(f"Calendar or project mismatch for {huc}")
    files = [project, table, manifest, work / f"{site}.nldi.json", work / f"{site}.flowline.json"]
    if record["sha256"] != {p.name: batch.digest(p) for p in files}:
        raise ValueError(f"Changed reach inputs for {huc}")
    raw = json.loads(manifest.read_bytes())
    for suffix in ("csv", "geojson", "station.geojson"):
        source = work / f"{site}.{suffix}"
        if raw["sha256"][source.name] != batch.digest(source):
            raise ValueError(f"Changed USGS observation snapshot for {huc}")
    for name, expected in decision["inventory_sha256"].items():
        if Path(name).name != name or batch.digest(work / "batch" / name) != expected:
            raise ValueError(f"USGS station or time series inventory changed for {huc}")


def ledger(root):
    cache = root / "usgs" / "batch"
    statuses = index_by_huc(read_table(cache / "status.csv"))
    selected = index_by_huc(read_table(cache / "selected.csv"))
    locks = index_by_huc([json.loads(p.read_bytes()) for p in (root / "expand" / "locked").glob("*.json")])
    marked = {h for h, item in statuses.items() if item["status"] == "selected"}
    if (not set(locks) == set(selected) == marked or len(locks) != 24 or set(locks) & batch.PILOTS
            or len({r["site"] for r in locks.values()}) != len(locks)
            or sorted(r["order"] for r in locks.values()) != list(range(1, 25))):
        raise ValueError("Expected the same 24 distinct basins and stations in both rosters")
    candidates = defaultdict(list)
    for row in read_table(cache / "candidates.csv"):
        candidates[row["huc"]].append(row)
    rain_sha = batch.digest(root / "expand.parquet")
    for huc, lock in locks.items():
        check_lock(root, lock, selected[huc], candidates[huc], rain_sha)
    members = Path(__file__).with_name("nam_members.txt").read_text(encoding="ascii").splitlines()
    hucs = [line.split()[1][:-4] for line in members]
    if len(set(hucs)) != 132 or set(statuses).difference(hucs) or set(candidates).difference(statuses):
        raise ValueError("Unexpected NAM inventory")
    projects = []
    for huc in hucs:
        state = statuses.get(huc, {})
        outcome = state.get("status", "not_screened" if huc.startswith("07") else "outside_region")
        details = candidates[huc]
        reason = state.get("reason", "")
        if outcome == "no_spatial_match" or outcome == "no_qualified_calendar":
            reason = "|".join(sorted({r["status"] for r in details}))
        if outcome == "pending" and reason not in ("incomplete_spatial_screen", "incomplete_daily_screen"):
            reason = "incomplete_review"
        projects.append(dict(huc=huc, outcome=outcome, reason=reason,
                             candidates=len(details) if details or outcome == "no_series" else "",
                             qualified=sum(r["status"] in ("qualified", "selected") for r in details)
                             if details and outcome != "pending" else "", order=locks.get(huc, {}).get("order", ""),
                             **{k: selected.get(huc, {}).get(k, "") for k in batch.FIELDS[1:-1]}))
    stations = [row for huc in hucs for row in candidates[huc]]
    return projects, stations


def export(root, out):
    projects, stations = ledger(root)
    out.mkdir(parents=True, exist_ok=True)
    batch.report(out / "projects.csv", projects, list(projects[0]))
    batch.report(out / "stations.csv", stations, (*batch.FIELDS[:-1], "status"))
    print("Projects", Counter(p["outcome"] for p in projects))
    print("Stations", Counter(r["status"] for r in stations))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    export(args.work, args.out)
