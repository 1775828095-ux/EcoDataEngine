"""Freeze eligible new HUC8s without opening test scores and run the five arms.

Disk layout matches the two pilot folders. Only the 2016–19 comparisons are
needed here. Each single-source simulation uses the original precipitation.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import csv
from hashlib import sha256
import json
import os
import re
import subprocess
import sys
import time

from swat_native import digest
from swat_weather import BASINS

ARMS = ("single", "fixed", "uniform", "candidate", "delivered")
BATCH = "expand"


def row_binding(row):
    huc, site = row["huc"], row["site"]
    if not re.fullmatch(r"07[0-9]{6}", huc) or huc in BASINS:
        raise ValueError(f"Invalid or previously counted HUC8 {huc}")
    if not re.fullmatch(r"[0-9]{8,15}", site):
        raise ValueError("Invalid USGS station")
    comid, channel = int(row["comid"]), int(row["channel"])
    if min(comid, channel) < 1:
        raise ValueError("Invalid reach")
    return huc, (site, comid, channel)


def eligible(row, meta):
    huc, (site, comid, channel) = row_binding(row)
    if (meta["station_id"], meta["huc8"], int(meta["comid"]), meta["channel"]) != (
            site, huc, comid, channel):
        raise ValueError("USGS identity differs from frozen selection")
    if (meta["year"] != 2019 or meta["external_recalls"] != 0
            or not 120 <= meta["eligible_days"] <= 365
            or not abs(meta["area_difference_pct"]) <= 10
            or not 0 <= meta["gauge_to_flowline_m"] <= 250):
        raise ValueError(f"Outside frozen coverage or geometry limits for {huc}")


def atomic_record(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    with temp.open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    try:
        os.link(temp, path)
    finally:
        temp.unlink()


def request_id(bindings):
    """Stable identity for the reach list regardless of JSON whitespace."""
    return sha256(json.dumps(sorted(bindings),separators=(",",":")).encode("ascii")).hexdigest()


def ingest(work, *, path=None, limit=24, spatial_only=False, requested=None):
    """Enroll in first-complete waves. Never rank or exclude using performance."""
    base = work/BATCH
    source = work/"usgs"/"batch"
    path = path or source/"selected.csv"
    if requested is not None and path == source/"selected.csv":
        raise ValueError("A frozen output roster requires a separate enrollment file")
    current = {p.stem: json.loads(p.read_bytes()) for p in (base/"locked").glob("*.json")}
    sites = {d["site"] for d in current.values()}
    if len(sites) != len(current):
        raise ValueError("Duplicate station among frozen cases")
    choices = {}
    with (source/"spatial.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            h, target = row_binding(row)
            choices.setdefault(h, set()).add(target)
    if requested is not None:
        roster = {}
        with requested.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                h, target = row_binding(row)
                roster.setdefault(h, set()).add(target)
        for h, requested_targets in roster.items():
            if h not in choices or not choices[h].issubset(requested_targets):
                raise ValueError(f"Review changed spatial bindings for {h}")
        choices = roster
    for h, bindings in choices.items():
        p = base/"requests"/(h+".json")
        if not p.exists():
            atomic_record(p, sorted(bindings))
        elif not bindings.issubset(set(map(tuple, json.loads(p.read_bytes())))):
            raise ValueError(f"Gauge roster changed after output setup {h}")
    if spatial_only:
        return
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if requested is not None:
        with (source/"selected.csv").open(encoding="utf-8-sig", newline="") as f:
            selected = set(map(row_binding, csv.DictReader(f)))
        if set(choices) != {r["huc"] for r in rows} or not set(map(row_binding,rows)) <= selected:
            raise ValueError("Roster and selected gauges do not agree")
    if len(rows) != len({r["huc"] for r in rows}):
        raise ValueError("Multiple selected stations for one HUC8")
    rain_sha = digest(work/"expand.parquet")
    for row in sorted(rows, key=lambda r:(int(r.get("order", 0)),r["huc"])):
        h, target = row_binding(row)
        site, comid, channel = target
        if h in current:
            if (current[h]["site"], current[h]["comid"], current[h]["channel"]) != target:
                raise ValueError(f"Refusing to reselect {h}")
            continue
        if len(current) >= limit:
            continue
        if site in sites or site in {v[0] for v in BASINS.values()}:
            raise ValueError("Reused station")
        if target not in choices.get(h, set()):
            raise ValueError("Gauge not in preregistered river reaches")
        reach = work/"usgs"/(site+".2019.reach.json")
        meta = json.loads(reach.read_bytes())
        eligible(row, meta)
        for f in [work/"basins"/(h+".zip"), work/"usgs"/(site+".2019.csv")]:
            if digest(f) != meta["sha256"][f.name]:
                raise ValueError("Changed gauge or project")
        if requested is not None and (row["rain_sha256"] != rain_sha
                or row["observations_sha256"] != meta["sha256"][site+".2019.csv"]
                or row["channels_sha256"] != request_id(targets(work,h))
                or row["archive_sha256"] != meta["sha256"][h+".zip"]
                or int(row["eligible_days"]) != meta["eligible_days"]):
            raise ValueError("Rainfall, archive or gauge calendar changed since selection")
        data = dict(huc=h, site=site, comid=comid, channel=channel, order=len(current)+1,
                    eligible_days=meta["eligible_days"], reach_sha256=digest(reach),
                    archive_sha256=meta["sha256"][h+".zip"], rain_sha256=rain_sha,
                    requests_sha256=digest(base/"requests"/(h+".json")))
        atomic_record(base/"locked"/(h+".json"), data)
        current[h] = data
        sites.add(site)
        print("enrolled", h, site, data["order"], flush=True)


def targets(work, huc):
    if not re.fullmatch(r"07[0-9]{6}", huc) or huc in BASINS:
        raise ValueError("Invalid HUC")
    f = work/BATCH/"requests"/(huc+".json")
    requests = [row_binding(dict(huc=huc, site=s, comid=c, channel=n))[1]
                for s,c,n in json.loads(f.read_bytes())]
    if not requests:
        raise ValueError("No independently matched gauges")
    return requests


def check_frozen(work, huc):
    req = targets(work, huc)
    base = work/BATCH
    data = json.loads((base/"locked"/(huc+".json")).read_bytes())
    h, binding = row_binding(data)
    if h != huc or binding not in req:
        raise ValueError("Binding changed")
    reach = work/"usgs"/(binding[0]+".2019.reach.json")
    meta = json.loads(reach.read_bytes())
    eligible(data, meta)
    for f, expected in [
        (reach, data["reach_sha256"]),
        (work/"usgs"/(binding[0]+".2019.csv"), meta["sha256"][binding[0]+".2019.csv"]),
        (work/"basins"/(huc+".zip"), data["archive_sha256"]),
        (work/"expand.parquet", data["rain_sha256"]),
        (base/"requests"/(huc+".json"), data["requests_sha256"])
    ]:
        if digest(f) != expected:
            raise ValueError(f"Changed selection input {f.name}")
    return binding


def wait_for_memory(action, max_wait=3600):
    """Keep headroom on the Windows host shared with WRF and CAMx."""
    if os.name != "nt":
        return
    import ctypes
    class Memory(ctypes.Structure):
        _fields_ = [("size", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (key, ctypes.c_ulonglong) for key in
            ("total", "free", "commit", "commit_free", "virtual", "virtual_free", "extended")]
    status = Memory()
    status.size = ctypes.sizeof(status)
    deadline = time.monotonic() + max_wait
    needed = (2700 if action in {"score","policy"} else 2350) * 1024**2
    while ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        if min(status.free, status.commit_free) >= needed:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError("Insufficient memory for a new worker, retry after other solvers finish")
        time.sleep(15)
    raise OSError("Could not inspect host memory")


def perform(work, huc, action):
    # Serialize heavy initialization with other native solvers on a shared host.
    window = work/BATCH/"reserve_until"
    if window.exists():
        until = float(window.read_text(encoding="ascii"))
        while window.exists() and time.time() < until:
            time.sleep(min(10., max(0., until-time.time())))
    wait_for_memory(action)
    from swat_arms import run
    from swat_results import read_run
    where = work/"swat"/huc
    req = targets(work, huc)
    binding = req[0] if action == "single" else check_frozen(work, huc)
    if action != "single":
        _, record = read_run(where, huc, "single")
        if record["archive_sha256"] != digest(work/"basins"/(huc+".zip")):
            raise ValueError("Baseline from different release")
    if action in ARMS:
        if (where/(action+".json")).exists():
            read_run(where, huc, action)
            return
        run(work, huc, action, binding=binding, extra_outputs=req, timeout=7200)
        read_run(where, huc, action)
    elif action == "policy":
        from swat_policy import compute
        compute(work, huc, expansion=True)
    elif action == "score":
        from swat_results import summarize
        from swat_diagnostics import diagnostics
        from swat_impact import review
        from swat_receipts import receipts, changes
        cohort = {huc:binding}
        out = work/BATCH/"results"/huc
        diagnostics(work, out, BATCH, cohort=cohort)
        summarize(work, out, BATCH, cohort=cohort)
        review(work, out, cohort)
        receipts(work, out, BATCH, cohort=cohort, historical=False)
        changes(out)
        marker = out/"complete.json"
        checks = {p.name:digest(p) for p in sorted(out.glob("*.csv"))}
        if not marker.exists():
            atomic_record(marker, checks)
        elif json.loads(marker.read_bytes()) != checks:
            raise ValueError("Result changed on replay")
    else:
        raise ValueError(action)


def stage(work, huc):
    folder = work/"swat"/huc
    base = work/BATCH
    for arm in ARMS:
        if arm == "fixed":
            if not (base/"locked"/(huc+".json")).is_file():
                return "await_gauge"
            if not (folder/"policy/decisions.json").is_file():
                return "policy"
        p = folder/(arm+".json")
        if not p.is_file():
            return "running_or_interrupted" if (folder/arm).exists() else arm
        try:
            info = json.loads(p.read_bytes())
        except json.JSONDecodeError:
            return "running_or_interrupted"
        if not info["success"]:
            return "failed" if "exit" in info or "failure" in info else "running_or_interrupted"
    return "done" if (base/"results"/huc/"complete.json").exists() else "score"


def schedule(work, workers, watch, preflight=False):
    """Use bounded worker processes, isolated logs and no overlapping runs per HUC."""
    base = work/BATCH
    logs = base/"logs"
    logs.mkdir(parents=True, exist_ok=True)
    stop = time.monotonic()+watch
    env = dict(os.environ, ECODATA_DS_MAX_CALLS="0", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", NUMBA_NUM_THREADS="1", MKL_NUM_THREADS="1")
    def execute(h, action):
        log = logs/f"{h}-{action}.log"
        with log.open("ab") as output:
            return subprocess.call([sys.executable, "-B", str(Path(__file__).resolve()),
                "--work", str(work), "step", h, action], env=env, stdout=output,
                stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    bad = set()
    running = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while True:
            for h, (name, task) in list(running.items()):
                if task.done():
                    rc = task.result()
                    del running[h]
                    if rc:
                        bad.add(h)
                    print(time.ctime(), h, name, "exit", rc, flush=True)
            tasks = []
            for p in sorted((base/("requests" if preflight else "locked")).glob("*.json")):
                h = p.stem
                if h in running or h in bad:
                    continue
                action = stage(work,h)
                if action == "failed":
                    bad.add(h)
                if action in (*ARMS, "policy", "score"):
                    tasks.append((h, action))
            # Prefer completing enrolled cases. Keep memory-intensive calibration serial.
            for h, action in sorted(tasks, key=lambda t: (t[1]=="single", t[0])):
                if len(running) >= workers:
                    break
                if action == "policy" and any(q[0] == "policy" for q in running.values()):
                    continue
                if action == "score" and any(q[0] == "score" for q in running.values()):
                    continue
                running[h] = (action, pool.submit(execute, h, action))
                print(time.ctime(), h, action, "started", flush=True)
            if not running and time.monotonic() >= stop:
                break
            time.sleep(5)
    states = {p.stem:stage(work,p.stem) for p in (base/"locked").glob("*.json")}
    incomplete = {h:state for h,state in states.items() if state != "done"}
    if bad or incomplete:
        raise RuntimeError(f"Inspect logs in {logs}. Failed: {sorted(bad)}. Incomplete: {incomplete}")
    if not states and not preflight:
        raise RuntimeError("No locked cases to run")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True)
    sub = ap.add_subparsers(dest="command", required=True)
    en = sub.add_parser("enroll")
    en.add_argument("--selected", type=Path)
    en.add_argument("--requested", type=Path, help="Replay the original output requests alongside --selected")
    en.add_argument("--spatial-only", action="store_true")
    en.add_argument("--limit", type=int, default=24, choices=range(1,25))
    run = sub.add_parser("run")
    run.add_argument("--workers", type=int, choices=range(1,9), default=4)
    run.add_argument("--watch", type=int, default=0, help="Seconds to accept additional enrollments")
    run.add_argument("--preflight", action="store_true", help="Also run single for spatially bound gauges")
    step = sub.add_parser("step")
    step.add_argument("huc")
    step.add_argument("action", choices=(*ARMS,"policy","score"))
    args = ap.parse_args()
    if args.command == "enroll":
        ingest(args.work, path=args.selected, limit=args.limit, spatial_only=args.spatial_only,
               requested=args.requested)
    elif args.command == "run":
        schedule(args.work,args.workers,args.watch,args.preflight)
    else:
        perform(args.work,args.huc,args.action)
