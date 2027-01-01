"""Recompute W23 +3 h scores from published pairs, independent of local WRF assets."""
import argparse
import csv
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json
import math
from pathlib import Path

if __package__:
    from . import wrf_expansion as plan, wrf_asof as asof
    from .wrf_archive import SITES
else:
    import wrf_expansion as plan, wrf_asof as asof
    from wrf_archive import SITES

ARMS = ("single", "fixed", "platform", "trial")
FOLDER = Path(__file__).resolve().parents[2] / "docs/validation/downstream/wrf"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(folder, stem, suffix):
    with (folder / f"{stem}_{suffix}.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def rmse(rows, model, truth):
    if not rows:
        return ""
    value = math.sqrt(math.fsum((float(p[model])-float(p[truth]))**2 for p in rows)/len(rows))
    require(math.isfinite(value), "Nonfinite score")
    return Decimal(f"{value:.5f}")


def validate_vintage(day, origin, dates, source=None):
    """Recheck producer chronology, not just an early server timestamp."""
    issue = datetime.strptime(day, "%Y%m%d").replace(tzinfo=timezone.utc)
    stamp = issue - timedelta(days=asof.LAG_DAYS)
    expected = asof.SOURCE + f"{stamp:%Y%m}/oisst-avhrr-v02r01.{stamp:%Y%m%d}.nc"
    # Early W23 trials recorded dates at the top level, without a screening status.
    require(origin.get("status", "ACCEPTED") == "ACCEPTED" and origin.get("source") == expected,
            f"{day}: rejected or misdated OISST")
    canonical = asof.check_times(dates, issue)
    if "dates" in origin:
        require(asof.check_times(origin["dates"], issue) == canonical, f"{day}: inconsistent OISST dates")
    server = datetime.fromisoformat(origin.get("server_last_modified") or "")
    require(server.tzinfo and datetime.fromisoformat(canonical["date_modified"]) <= server < issue,
            f"{day}: late or inconsistent OISST server revision")
    if source is not None:
        require(source.name == expected.rsplit("/", 1)[1] and source.stat().st_size == origin["bytes"]
                and plan.digest(source) == origin["sha256"], f"{day}: unexpected OISST file")
        with asof.Dataset(source) as ds:
            actual = asof.check_times({k: getattr(ds, k, None) for k in asof.TIMES}, issue)
            require(actual == canonical and ds["ice"].dimensions == ds["sst"].dimensions,
                    f"{day}: OISST metadata differs from receipt")
    return int((issue - server).total_seconds())


def validate_cycle(day, info, pairs, water, metrics):
    start = datetime.strptime(day, "%Y%m%d")
    require(info["cycle"] == day, f"{day}: wrong cycle")
    validate_vintage(day, info["origin"], info["dates"])
    require(set(info["cases"]) == set(ARMS), f"{day}: missing native arm")
    require(len(water) == len({w["station"] for w in water}) == info["buoy_count"],
            f"{day}: invalid buoy coverage")
    require(all(abs(float(w["offset_seconds"])) <= 600 and 0 <= float(w["distance_km"]) <= 24
                for w in water), f"{day}: invalid buoy offsets")
    rows = [m for m in metrics if m["qc"] == "passed"]
    require(len(rows) == 4 and {m["arm"] for m in rows} == set(ARMS), f"{day}: duplicate scores")
    reference = None
    for row in rows:
        arm = row["arm"]
        require(info["cases"][arm]["real_wrf_exits"] == ["real.exe 0", "wrf.exe 0"],
                f"{day}: native solver failure")
        chosen = [p for p in pairs if p["arm"] == arm and p["qc"] == "passed"]
        require(len(chosen) == int(row["paired"]) == len({p["station"] for p in chosen}) > 0,
                f"{day}: duplicate or missing station")
        require(int(row["planned"]) == len(SITES) and int(row["stations"]) == len(chosen)
                and int(row["unpaired"]) == len(SITES)-len(chosen), f"{day}: incorrect missing count")
        keys = set()
        for p in chosen:
            require(p["station"] in SITES and abs(float(p["offset_minutes"])) <= 10
                    and 0 <= float(p["distance_km"]) <= 24, f"{day}: station outside W23 window")
            time = datetime.fromisoformat(p["wrf_utc"])
            require(time == start+timedelta(hours=3) and time+timedelta(minutes=float(p["offset_minutes"]))
                    == datetime.fromisoformat(p["obs_utc"]), f"{day}: timestamp mismatch")
            keys.add(tuple(p[k] for k in ("station", "obs_utc", "lat", "lon", "row", "col", "obs_C", "obs_m_s")))
        if reference is None:
            reference = keys
        require(keys == reference and row["role"] == info["role"], f"{day}: unmatched cohorts")
        for unit in ("C", "m_s", "K"):
            observed = (rmse(water, arm+"_K", "observed_K") if unit == "K"
                        else rmse(chosen, "wrf_"+unit, "obs_"+unit))
            actual = row["rmse_"+unit]
            require((observed == "" and actual == "") or (actual and observed == Decimal(actual)),
                    f"{day}: {arm} {unit} score mismatch")
    if not info["adopted"]:
        require(all(float(w["single_K"]) == float(w["platform_K"]) for w in water),
                f"{day}: inconsistent SST fallback")
        require(info["default"] == "original_GFS", f"{day}: unknown fallback")
        for key in ("wrf_C", "wrf_m_s"):
            arm_values = lambda arm: {p["station"]:float(p[key]) for p in pairs
                                      if p["arm"] == arm and p["qc"] == "passed"}
            require(arm_values("single") == arm_values("platform"), f"{day}: changed fallback")
    return rows


def check_plan(completed, final):
    expected = plan.eligible()[:plan.TARGET]
    require(tuple(completed) == expected[:len(completed)], "Nonconsecutive or reordered W23 results")
    if final:
        require(len(completed) == len(expected) == plan.TARGET, "Incomplete W23 expansion")


def audit(folder, *, final=False, coverage=None, changes=None):
    days, results = set(), defaultdict(list)
    for batch in ("trial", "trial_extra", "expand"):
        runs = json.loads((folder / f"{batch}_runs.json").read_text(encoding="utf8"))
        complete = [c["cycle"] for c in read(folder,batch,"cases") if c["status"] == "COMPLETE"]
        require(sorted(complete) == sorted(runs) and not days.intersection(runs),
                f"{batch}: missing or repeated weather period")
        if batch == "expand":
            check_plan(complete, final)
        days.update(complete)
        panels = [read(folder, batch, k) for k in ("pairs","sst_pairs","metrics")]
        require(all(p["cycle"] in runs for panel in panels for p in panel), "Unregistered case")
        for day, info in runs.items():
            rows = validate_cycle(day, info, *[[p for p in panel if p["cycle"] == day] for panel in panels])
            table = {r["arm"]:r for r in rows}
            if coverage is not None:
                matched = {p["station"] for p in panels[0] if p["cycle"] == day and p["qc"] == "passed"}
                coverage.append(dict(cycle=day, role=info["role"], native_complete=1, adopted=int(info["adopted"]),
                                     complete_six=int(len(matched) == len(SITES)), passed=len(matched),
                                     missing="|".join(sorted(set(SITES)-matched)), buoys=info["buoy_count"]))
            if changes is not None:
                differences = {}
                for u in ("K", "C", "m_s"):
                    a, b = (table[arm]["rmse_"+u] for arm in ("trial", "single"))
                    differences["delta_"+u] = Decimal(a)-Decimal(b) if a and b else ""
                changes.append(dict(cycle=day, role=info["role"], **differences))
            for arm in ("platform", "trial"):
                for ref in ("single", "fixed"):
                    for metric in ("rmse_C","rmse_m_s","rmse_K"):
                        a, b = table[arm][metric], table[ref][metric]
                        results[info["role"],arm,ref,metric].append(Decimal(a)-Decimal(b) if a and b else None)
    if final:
        require(len(days) == 30, "Unexpected number of unique weather periods")
    for keys, deltas in sorted(results.items()):
        vals = [v for v in deltas if v is not None]
        yield dict(zip(("role","arm","reference","metric"),keys), scored=len(vals),
                   missing=len(deltas)-len(vals), improved=sum(v < 0 for v in vals),
                   unchanged=vals.count(0), worse=sum(v > 0 for v in vals),
                   mean_delta=format(sum(vals)/len(vals), ".7f") if vals else "")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=FOLDER)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--changes", type=Path, help="Write paired trial-minus-GFS deltas by cycle")
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--final", action="store_true", help="Require the exact 24 predeclared cycles plus six earlier ones")
    options = parser.parse_args()
    coverage, changes = [], []
    rows = list(audit(options.folder, final=options.final, coverage=coverage, changes=changes))
    for dest, data in ((options.output, rows), (options.coverage, coverage), (options.changes, changes)):
        if dest is None:
            continue
        with dest.open("w", encoding="utf8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=data[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
