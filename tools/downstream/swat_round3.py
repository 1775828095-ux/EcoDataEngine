"""Reopen unscreened and rate-limited NAM basins. Never select on model outcome."""
import argparse
import csv
import json
from pathlib import Path
import shutil
from zipfile import ZipFile

import usgs_batch
from swat_native import digest

OLD = Path(__file__).resolve().parents[2] / "docs/validation/downstream/swat/expanded"
PRIMARY = ("07050004", "07080203", "07110002")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def table(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def candidates(archive):
    records = rows(OLD/"screening/projects.csv")
    historical = {row["huc8"] for row in rows(OLD/"cases.csv")}
    pool = {row["huc"]:row["outcome"] for row in records if row["outcome"] in {"not_screened","pending"}}
    if (len(records) != 132 or len(pool) != 53 or len(historical) != 30
            or pool.keys() & historical or len(set(r["huc"] for r in records)) != len(records)):
        raise ValueError("Changed enrollment or prior cohort")
    result = []
    for h, prior in pool.items():
        path = archive/"basins"/(h+".zip")
        with ZipFile(path) as project:
            external = usgs_batch.external_inputs(project,h)
        result.append(dict(huc=h, prior=prior, zip_bytes=path.stat().st_size,
                           external_recalls=len(external)))
    return sorted(result, key=lambda r:(r["zip_bytes"],r["huc"]))


def check_primary(queue, selected, previous):
    eligible = [r["huc"] for r in queue if r["external_recalls"] == 0]
    if tuple(eligible[:len(PRIMARY)]) != PRIMARY:
        raise ValueError("Unexpected project order")
    lookup = {r["huc"]:r for r in selected}
    sites = {r["site"] for r in selected}
    if (len(lookup) != len(selected) or len(sites) != len(selected)
            or sites & {r["station_id"] for r in previous}
            or set(lookup) - set(eligible) or not set(PRIMARY) <= set(lookup)):
        raise ValueError("Unexpected station reuse, incomplete or duplicate enrollment")
    return [lookup[h] for h in PRIMARY]


def screen(archive, work, offline):
    """Use historical regional catalogues. Acquire only missing geometry and raw daily pages."""
    queue = candidates(archive)
    requested = [r["huc"] for r in queue if not r["external_recalls"]]

    def copy(relative):
        source, dest = archive/relative, work/relative
        if dest.exists():
            if digest(dest) != digest(source):
                raise ValueError("Changed original input "+relative)
        else:
            dest.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(source,dest)

    copy("expand.parquet")
    for h in requested:
        copy("basins/"+h+".zip")
        stations, files = usgs_batch.inventory(archive/"usgs/batch",h[:4],True)
        for filename in files:
            copy("usgs/batch/"+filename)
        for station, _ in stations.get(h,[]):
            for ext in (".nldi.json",".flowline.json"):
                path = "usgs/"+station["id"][5:]+ext
                if (archive/path).is_file():
                    copy(path)
    results = usgs_batch.run(work,requested,offline=offline)
    outcomes = {r["huc"]:r["status"] for r in results}
    selected = rows(work/"usgs/batch/selected.csv")
    enrolled = check_primary(queue,selected,rows(OLD/"cases.csv"))
    lookup = {r["huc"]:r for r in selected}
    for row in queue:
        h = row["huc"]
        row.update(outcome=outcomes.get(h,"nonlocal_input"),allotted=int(h in PRIMARY),
                   site=lookup.get(h,{}).get("site",""), eligible_days=lookup.get(h,{}).get("eligible_days",""))
    table(work/"report/screening.csv",queue)
    table(work/"report/eligible.csv",selected)
    checks = rows(work/"usgs/batch/candidates.csv")
    table(work/"report/station_checks.csv",
          [{k:v for k,v in r.items() if k != "reason"} for r in checks])
    table(work/"primary.csv",enrolled)
    print(len(selected),"meeting spatial and calendar requirements,",len(enrolled),"enrolled")
    if "pending" in outcomes.values():
        raise SystemExit(2)


def inspect_weather(work, huc, verified, historical_locations):
    """Recompute archived rainfall decisions and compare to a development-only station roster."""
    import numpy as np
    import pandas as pd
    from swat_holdout_audit import frozen_arms
    from swat_policy import local_inputs, support, InsufficientSupport
    from swat_results import YEAR_DAYS

    base = work/"swat"/huc
    policy = base/"policy"
    plans = json.loads((policy/"decisions.json").read_bytes())
    if set(plans) != set(verified.zone) or len(plans) != len(verified):
        raise ValueError("Different weather network")
    locked = work/"expand.parquet"
    archive_hash = digest(locked)
    panel, loc = support(locked,projects=base/"single")
    panel2, loc2 = support(historical_locations,projects=base/"single")
    records = []
    for r in verified.itertuples():
        zone = r.zone
        decision = plans[zone]
        path = policy/(zone+".csv")
        original = base/"single"/(zone+".pcp")
        audit = policy/zone/"audit.json"
        review = json.loads(audit.read_bytes())
        dates = pd.read_csv(path,index_col="date",parse_dates=["date"])
        if (digest(original) != decision["source_sha256"] or digest(path) != decision["sha256"]
                or decision["gauge_sha256"] != archive_hash or decision["verdict"] != r.verdict
                or review["verdict"] != r.verdict or not dates.index.equals(YEAR_DAYS)
                or decision["reference"] in decision["donors_km"]
                or decision["accepted"] != bool(r.accepted)):
            raise ValueError("Weather, provenance, station or date mismatch")
        active = dates.delivered.ne(dates.single)
        if active.sum() != r.changed_days or (not decision["accepted"] and active.any()):
            raise ValueError("Inconsistent rainfall edit")
        def inputs(gauges, locations):
            try:
                frame, available, binding = local_inputs(original,gauges,locations)
            except InsufficientSupport:
                return None
            if (frame.loc[frame.grid_time.dt.year.eq(2019),"observed"].notna().any()
                    or binding["reference"] in binding["donors_km"]):
                raise ValueError("Target-year reference leaked")
            return frame, available, binding
        baseline = inputs(panel,loc)
        strict = inputs(panel2,loc2)
        same_stations = baseline is None and strict is None
        same_inputs = same_stations
        if baseline is not None and strict is not None:
            same_stations = baseline[2] == strict[2]
            same_inputs = (same_stations and np.array_equal(baseline[1],strict[1])
                           and baseline[0].equals(strict[0]))
        if r.verdict == "UNSUPPORTED":
            if not dates.eq(dates.single,axis=0).all().all():
                raise ValueError("Unsupported zone changed")
            paired = 0
        else:
            if baseline is None or any(decision[k] != v for k,v in baseline[2].items()):
                raise ValueError("Different donor or reference")
            repro, direct, _ = frozen_arms(*baseline[:2],review,decision,2019)
            pd.testing.assert_frame_equal(dates,repro.loc["2019"],check_names=False,check_freq=False,
                                          check_exact=True)
            if int(direct.loc["2019"].sum()) != r.aux_amount_days:
                raise ValueError("Unmatched auxiliary contribution")
            paired = int((active & panel[decision["reference"]].reindex(YEAR_DAYS).notna()).sum())
        records.append(dict(huc=huc, zone=zone, connected=r.connected, verdict=r.verdict,
                            accepted=r.accepted, reference=decision["reference"],
                            donors=len(decision["donors_km"]), proxy_days=r.proxy_n,
                            changed_days=r.changed_days, paired_edits=paired,
                            aux_amount_days=r.aux_amount_days, same_stations=int(same_stations),
                            same_inputs=int(same_inputs), audit_sha256=digest(audit),
                            weather_sha256=digest(path)))
    return records


def prepare_locations(work, raw):
    from swat_holdout_weather import extract, hold_locations
    source = json.loads((OLD.parent/"calendar/protocol.json").read_bytes())
    if digest(raw) != source["sha256"]:
        raise ValueError("Different GHCN source")
    all_days = extract(raw,2015,2019)
    locations = work/"development_only.parquet"
    hold_locations(all_days,all_days.loc[all_days.time_utc < "2018-01-01"]).to_parquet(locations,index=False)
    return locations


def report(archive, work, source):
    import pandas as pd
    from swat_arms import ARMS
    from swat_calendar_report import draw
    from swat_expand import check_frozen, stage
    from swat_native import ENGINE
    from swat_results import score_basin

    output = work/"report"
    selected = check_primary(candidates(archive),rows(output/"eligible.csv"),rows(OLD/"cases.csv"))
    if digest(archive/"expand.parquet") != digest(work/"expand.parquet"):
        raise ValueError("Changed rainfall source")
    if {p.stem for p in (work/"expand/locked").glob("*.json")} != set(PRIMARY):
        raise ValueError("Added or omitted project")
    history = prepare_locations(work,source)
    weather, all_scores, all_runs, comparisons, series = [], [], [], [], {}
    files = ("exposure","cases","upstream_proxy","weather_review")
    for name in files:
        frames = [pd.read_csv(work/"expand/results"/h/(name+".csv"),dtype=str,keep_default_na=False)
                  for h in PRIMARY]
        pd.concat(frames,ignore_index=True).to_csv(output/(name+".csv"),index=False,lineterminator="\n")
    for chosen in selected:
        huc = chosen["huc"]
        folder = work/"swat"/huc
        result = work/"expand/results"/huc
        binding = check_frozen(work,huc)
        if digest(archive/"basins"/(huc+".zip")) != digest(work/"basins"/(huc+".zip")):
            raise ValueError("Changed input archive")
        checks = json.loads((result/"complete.json").read_bytes())
        if (stage(work,huc) != "done" or any(digest(result/f) != v for f,v in checks.items())
                or binding != (chosen["site"],int(chosen["comid"]),int(chosen["channel"]))):
            raise ValueError("Incomplete native comparisons or changed gauge")
        scores, runs = score_basin(work,huc,binding,verify_pairs=True)
        if list(r["arm"] for r in runs) != list(ARMS):
            raise ValueError("Incomplete five-arm comparison")
        recorded = pd.read_csv(result/"metrics.csv",dtype={"site":str,"huc":str})
        pd.testing.assert_frame_equal(pd.DataFrame(scores),recorded,atol=1e-9,rtol=1e-10)
        verified = pd.read_csv(result/"weather_review.csv",dtype={"zone":str,"huc":str})
        weather.extend(inspect_weather(work,huc,verified,history))
        for rec in runs:
            root = folder/rec["run"]
            if (rec["exit"] != 0 or rec["engine_sha256"] != ENGINE
                    or any(b"successfully completed" not in p.read_bytes().lower()
                           for p in [root.with_suffix(".log"),root/"success.fin"])):
                raise ValueError("Missing SWAT+ 61.0 completion evidence")
            rec["policy_sha256"] = digest(folder/"policy/decisions.json")
            rec["project_sha256"] = digest(archive/"basins"/(huc+".zip"))
        series[huc] = pd.read_csv(folder/"pairs.csv",index_col="date",parse_dates=["date"])
        all_scores.extend(scores)
        all_runs.extend(runs)
        scores = pd.DataFrame(scores).set_index("arm")
        actual = scores.loc["delivered"]
        if not scores.n.eq(int(chosen["eligible_days"])).all():
            raise ValueError("Different eligibility")
        for control in ARMS[:-1]:
            base = scores.loc[control]
            change = actual.rmse-base.rmse
            comparisons.append(dict(huc=huc,site=chosen["site"],control=control,delta_rmse=change,
                result="tie" if abs(change)<1.e-9 else "better" if change<0 else "worse",
                delta_nse=actual.nse-base.nse,delta_kge=actual.kge-base.kge,
                delta_abs_pbias_pp=abs(actual.pbias)-abs(base.pbias),
                delta_abs_peak=abs(actual.peak_error_m3s)-abs(base.peak_error_m3s),
                delta_abs_lag=abs(actual.peak_lag_days)-abs(base.peak_lag_days)))
        print(huc,"verified",flush=True)
    for name, items in (("weather_paths",weather),("scores",all_scores),
                        ("receipts",all_runs),("comparisons",comparisons)):
        table(output/(name+".csv"),items)
    draw(pd.DataFrame(comparisons),series,2019,output,enrolled=len(selected))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("work",type=Path)
    parser.add_argument("--screen",action="store_true")
    parser.add_argument("--offline",action="store_true")
    parser.add_argument("--report",type=Path,metavar="GHCN")
    args = parser.parse_args()
    if args.screen:
        screen(args.archive,args.work,args.offline)
    if args.report:
        report(args.archive,args.work,args.report)


if __name__ == "__main__":
    main()
