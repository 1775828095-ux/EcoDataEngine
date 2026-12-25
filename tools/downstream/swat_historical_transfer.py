"""Historical diagnostic. Each batch of three was fixed before opening its 2015 discharge."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd

from swat_calendar import run_case
from swat_calendar_effects import flow_diagnoses, load_table
from swat_calendar_report import export
from swat_diagnostics import upstream_proxy
from swat_holdout_audit import ARMS, bind_transfer, frozen_arms, proxy, select_weather
from swat_holdout_weather import extract, hold_locations
from swat_native import digest
from swat_policy import background, local_inputs
from swat_replay_flow import REFERENCE
from swat_weather import BASINS, region_for


CASES = ("07140103", "07030004", "07110005", "07020006", "07020008", "07020010")
CALENDAR = REFERENCE.parent / "calendar"


def freeze(path, content):
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError("Conflicting frozen policy: "+str(path))
    else:
        path.write_bytes(content)


def edit_coverage(held, reference):
    """Use only dates where the delivered amount changed and a proxy was observed."""
    changed = held.delivered.ne(held.single)
    ref = reference.reindex(held.index)
    supported = changed & ref.notna()
    errors = held.loc[supported].sub(ref.loc[supported], axis=0)
    return dict(scored_changes=int(supported.sum()),
                **{"edit_rmse_"+arm:value for arm,value in errors.pow(2).mean().pow(.5).items()})


def prepare_basin(data, prior, out, huc, selected, future, source_hash):
    old = prior/"independent/swat"/huc/"policy"
    new = out/"replay/swat"/huc/"policy"
    new.mkdir(parents=True, exist_ok=True)
    plans = json.loads((old/"decisions.json").read_bytes())
    evidence = pd.read_csv(CALENDAR/"2014/receipts.csv", dtype={"huc":str})
    locked = evidence.loc[evidence.huc.eq(huc), "policy_sha256"]
    if (len(locked) != 5 or not locked.eq(digest(old/"decisions.json")).all()
            or set(plans) != set(selected.zone)):
        raise ValueError("Different 2014 policies or zone network")
    region = region_for(huc) if huc in BASINS else "expand"
    project = data/"swat"/huc/("original" if huc in BASINS else "single")
    path = prior/"inputs"/(region+"_2014.parquet")
    previous_hash = digest(path)
    dates = pd.date_range("2010-01-01", "2014-12-31")
    new_days = pd.date_range("2015-01-01", "2015-12-31")
    gauges, loc = select_weather(path, project, huc, dates)
    stations = pd.read_parquet(path, columns=["station_id","latitude","longitude","time_utc"])
    aligned = hold_locations(future, stations)
    targets = aligned.pivot(index="time_utc", columns="station_id", values="precipitation")
    targets.index = pd.to_datetime(targets.index)
    info, result = {}, []
    for row in selected.itertuples():
        zone = row.zone
        original = old/(zone+".csv")
        policy = plans[zone]
        weather = project/(zone+".pcp")
        audit = old/zone/"audit.json"
        report = json.loads(audit.read_bytes())
        if (policy["application_year"] != 2014 or policy["gauge_sha256"] != previous_hash
                or policy["sha256"] != digest(original) or policy["source_sha256"] != digest(weather)
                or policy["verdict"] != report["verdict"] or policy["accepted"] != bool(row.accepted)):
            raise ValueError("Changed training data, verdict or source file")
        if policy["verdict"] == "UNSUPPORTED":
            _,_,bg = background(weather, new_days)
            held = pd.DataFrame({key:bg for key in ARMS}, index=new_days)
            ref = pd.Series(dtype=float)
            stats = proxy(held, held.single, ref, np.zeros(len(held)))
        else:
            frame, available, binding = local_inputs(weather, gauges, loc, dates=dates)
            if any(policy[k] != v for k,v in binding.items()):
                raise ValueError("Reference or donors changed")
            frame, available = bind_transfer(frame, available, weather, targets, policy, year=2015)
            table, direct, raw = frozen_arms(frame, available, report, policy, 2014)
            if not table.loc["2014"].equals(pd.read_csv(original, index_col="date", parse_dates=["date"])):
                raise ValueError("Frozen replay differs on the original year")
            held = table.loc["2015"]
            ref = targets.reindex(columns=[policy["reference"]]).iloc[:,0]
            stats = proxy(held, raw, ref, direct.loc["2015"])
        dest = new/original.name
        freeze(dest, held.to_csv(index_label="date", float_format="%.2f", lineterminator="\n").encode())
        info[zone] = dict(source_sha256=policy["source_sha256"], sha256=digest(dest),
                          frozen_policy_sha256=digest(audit), gauge_sha256=source_hash,
                          original_plan_sha256=policy["sha256"], application_year=2015,
                          accepted=policy["accepted"], refitted=False, reference=policy["reference"],
                          donors_km=policy["donors_km"])
        result.append(dict(huc=huc, zone=zone, connected=row.connected, verdict=policy["verdict"],
                           accepted=int(policy["accepted"]), **stats, **edit_coverage(held,ref)))
    freeze(new/"decisions.json", json.dumps(info, sort_keys=True).encode())
    return result


def prepare(data, prior, source, out):
    protocol = json.loads((CALENDAR/"protocol.json").read_bytes())
    source_hash = digest(source)
    if source_hash != protocol["sha256"]:
        raise ValueError("GHCN archive changed")
    future = extract(source,2015,2015)
    zones = pd.read_csv(CALENDAR/"2014/zone_audit.csv", dtype={"huc":str,"zone":str})
    records = []
    for huc in CASES:
        selected = zones.loc[zones.huc.eq(huc)]
        records.extend(prepare_basin(data, prior, out, huc, selected, future, source_hash))
        print(huc, "2014 reproduced and 2015 frozen", flush=True)
    where = out/"audit/2015"
    where.mkdir(parents=True, exist_ok=True)
    records = pd.DataFrame(records)
    records.to_csv(where/"zone_audit.csv",index=False,lineterminator="\n")
    upstream_proxy(records).to_csv(where/"upstream_proxy.csv",index=False,lineterminator="\n")
    lock = dict(year=2015, historical_diagnostic=True, refitted=False, ghcn_sha256=source_hash,
                source_year=2014, zone_sha256=digest(where/"zone_audit.csv"),
                prior_policy_sha256={h:digest(prior/"independent/swat"/h/"policy/decisions.json")
                                     for h in CASES},
                policy_sha256={h:digest(out/"replay/swat"/h/"policy/decisions.json") for h in CASES})
    (where/"summary.json").write_text(json.dumps(lock, indent=2)+"\n",encoding="utf8",newline="\n")


def solve(data, out, batch):
    cases = pd.read_csv(REFERENCE/"cases.csv",dtype=str).set_index("huc8",drop=False)
    lock = json.loads((out/"audit/2015/summary.json").read_bytes())
    def one(h):
        if digest(out/"replay/swat"/h/"policy/decisions.json") != lock["policy_sha256"][h]:
            raise ValueError("Changed 2015 policy")
        return run_case(data, out/"replay", cases.loc[h].to_dict(), 2015)
    failed = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {h:pool.submit(one,h) for h in batch}
        for h, job in jobs.items():
            try:
                print(job.result(), "verified", flush=True)
            except Exception as exc:
                failed.append(h)
                print(h, type(exc).__name__, exc, flush=True)
    if failed:
        raise SystemExit("Incomplete runs: "+", ".join(failed))


def report(data, out, destination, batch):
    """Re-read native archives, then compare the same sites on both calendars."""
    work = out/"replay"
    audit = out/"audit/2015"
    lock = json.loads((audit/"summary.json").read_bytes())
    if (lock["year"] != 2015 or lock["refitted"] is not False
            or lock["zone_sha256"] != digest(audit/"zone_audit.csv")
            or lock["ghcn_sha256"] != json.loads((CALENDAR/"protocol.json").read_bytes())["sha256"]
            or any(lock["policy_sha256"][h] != digest(work/"swat"/h/"policy/decisions.json")
                   for h in batch)):
        raise ValueError("Unexpected policy in historical report")
    export(work, 2015, destination, archive=data, hucs=batch)
    zones = load_table(audit/"zone_audit.csv")
    zones = zones.loc[zones.huc.isin(batch)]
    upstream = upstream_proxy(zones)
    expected = load_table(audit/"upstream_proxy.csv")
    pd.testing.assert_frame_equal(upstream.reset_index(drop=True),
        expected.loc[expected.huc.isin(batch)].reset_index(drop=True))
    detail, peaks = flow_diagnoses(work, destination, 2015, zones, enrolled=len(batch))
    old = load_table(CALENDAR/"2014/comparisons.csv")
    now = load_table(destination/"comparisons.csv")
    cols = ["huc","site","control","upstream_days","delta_rmse","result","delta_abs_peak"]
    paired = now[cols].merge(old[cols], on=cols[:3], how="left",
                             suffixes=("_2015","_2014"), validate="one_to_one")
    for name, frame in (("diagnostics", detail), ("peaks", peaks), ("transfer", paired),
                        ("zone_audit", zones), ("upstream_proxy", upstream)):
        if name == "zone_audit" and len(batch) == len(CASES):
            (destination/"zone_audit.csv").write_bytes((audit/"zone_audit.csv").read_bytes())
        else:
            frame.to_csv(destination/(name+".csv"), index=False, lineterminator="\n")
    supported = upstream.loc[upstream.zone_days.gt(0)]
    pooled = {arm:float(np.sqrt(np.average(supported["proxy_rmse_"+arm]**2,
                                          weights=supported.zone_days))) for arm in ARMS}
    if len(batch) == len(CASES):
        edits = zones.loc[zones.connected.eq(1)]
        scored = edits.loc[edits.scored_changes.gt(0)]
        edit_rmse = {arm:float(np.sqrt(np.average(scored["edit_rmse_"+arm]**2,
                                                 weights=scored.scored_changes))) for arm in ARMS}
        lock.update(verified=len(detail), upstream_days=int(supported.zone_days.sum()),
                    upstream_changes=int(edits.changed_days.sum()),
                    upstream_scored_changes=int(scored.scored_changes.sum()),
                    upstream_scored_edits_rmse_mm=edit_rmse,
                    upstream_proxy_rmse_mm=pooled)
        (destination/"summary.json").write_text(json.dumps(lock, indent=2, allow_nan=False)+"\n",
                                                encoding="utf8", newline="\n")
    print("Upstream zone-days", int(supported.zone_days.sum()), "RMSE (mm)", pooled)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--prepare", nargs=2, type=Path, metavar=("PREVIOUS_ROUND","GHCN"))
    parser.add_argument("--solve", action="store_true")
    parser.add_argument("--batch", choices=["first","second","both"], default="both")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    batch = dict(first=CASES[:3],second=CASES[3:],both=CASES)[args.batch]
    if args.prepare:
        prepare(args.data, *args.prepare, args.out)
    if args.solve:
        solve(args.data, args.out, batch)
    if args.report:
        dest = args.out/("report" if args.batch=="both" else "report-"+args.batch)
        report(args.data, args.out, dest, batch)
