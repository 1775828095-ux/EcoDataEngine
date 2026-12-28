"""Check the W24 native receipts and both +3 h station panels, without reselecting cases."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
from decimal import Decimal
from pathlib import Path

if __package__:
    from . import wrf_round3 as run, wrf_published_audit as published, wrf_trial_report as scores
else:
    import wrf_round3 as run, wrf_published_audit as published, wrf_trial_report as scores

require = published.require
source = run.inputs
wa = source.archive
ARMS = published.ARMS
read = scores.report.read_rows
load = scores.report.read_json


def selections(directory):
    """Check allocations and NOAA receipts offline. Verification observations never enter the screen."""
    days = run.selection(directory)
    require(len(days) == 3, "three dated sources required")
    run.pin(directory/"weather.json",run.WEATHER_HASH)
    run.pin(directory/"inventory.json",run.BUOY_HASH)
    origins = load(directory/"origins.json")
    cases = read(directory/"expand_cases.csv")
    require(tuple(d["cycle"] for d in cases)==source.DAYS, "changed screening list")
    complete = tuple(d["cycle"] for d in cases if d["status"]=="COMPLETE")
    require(complete==days[:len(complete)], "out-of-order completion")
    for item in cases:
        day = item["cycle"]
        pin = origins[day]
        require(item["counted"]==str(int(day in complete)) and item["screen"]==pin["status"],
                "wrong completion count or screen")
        if pin["status"] != "ACCEPTED":
            require(item["status"] == pin["status"], "counted rejected cycle")
            continue
        require(day in days or item["status"]=="RESERVE", "unexpected extra cycle")
        when = datetime.strptime(day, "%Y%m%d").replace(tzinfo=timezone.utc)
        dates = source.history.asof.check_times(pin["dates"], when)
        require(datetime.fromisoformat(dates["date_modified"]) <=
                datetime.fromisoformat(pin["server_last_modified"]) < when, "late source")
    run.pin(source.DOC/"templates.json",run.TEMPLATE_HASH)
    manifest = load(directory/"templates.json")
    require(set(manifest)==set(run.TEMPLATES), "changed template list")
    for name in run.TEMPLATES:
        original = run.HERE/name
        run.pin(original, manifest[name]["original"])
        if name == "wrf_expand_batch.py":
            # Its isolated copy embeds the local platform checkout path.
            continue
        dated = run.dated(name, original.read_text("utf8"), days)
        require(manifest[name]["dated"]==hashlib.sha256(dated.encode()).hexdigest(), "changed template")
    return complete


def verify_native(day, info, directory, *, protocol_hash=source.PROTOCOL_HASH, templates=None):
    origins = load(directory/"origins.json")
    stations = load(directory/"weather.json")
    if templates is None:
        templates = load(directory/"templates.json")
    require(info["role"]=="new_weather_process" and info["cycle"]==day and
            info["origin"]==origins[day] and info["dates"]==origins[day]["dates"] and
            info["expansion_protocol_sha256"]==protocol_hash and
            info["protocol_sha256"]==run.OLD.digest(run.OLD.DOC/"trial_protocol.md") and
            info["decision_sha256"]==run.LOCK_HASH, "wrong cycle, input receipt or decision")
    require(info["gfs_fraction"]==0.75 and info["adopted"] is False and info["default"]=="original_GFS",
            "unexpected adoption or changed fraction")
    require(info["GHCNh_sha256"]=={s["key"]:s["source"]["sha256"] for s in stations if s["key"] in wa.SITES},
            "changed verification archive")
    require(info["new_solver_runs"]==5 and info["support"]>0 and
            info["program"]=="OUTPUT FROM WRF V4.3.3 MODEL", "unexpected run count or version")
    for lead, receipt in zip((0,3),info["GFS"],strict=True):
        require(receipt["lead_hours"]==lead and receipt["url"].endswith(
            f"/gfs.{day}/00/atmos/gfs.t00z.pgrb2.0p25.f{lead:03}"),"wrong forcing cycle")
    for guest, (mode,n) in zip(info["guests"], (("single",1),("review",3),("trial",1)), strict=True):
        script = "wrf_d01.sh" if mode=="single" else "wrf_skin.sh"
        require(guest["mode"]==mode and guest["guest_exit"]==0 and guest["real_wrf_runs"]==n
                and guest["solver_script_sha256"]==templates[script]["dated"], "wrong guest")
    for arm in ARMS:
        case = info["cases"][arm]
        require(case["real_wrf_exits"]==["real.exe 0","wrf.exe 0"] and not case["wrfbdy_changes"]
                and case["effective"]=={"SST_UPDATE":1,"SST_SKIN":0}
                and case["wrflowinp_residual_K"]==[0,0]
                and not set(case["wrflowinp_changes"])-{"SST"}
                and case["sst_transfer_max_K"]=={"real":0,"start":0,"end":0}, "physical check failed")
        diff = case["vs_single"]
        if arm in ("single","platform"):
            require(all(f["nonzero"]==0 and f["max_abs"]==0 for p in diff.values() for f in p.values()),
                    "default output changed")
        else:
            require(all(diff[p]["SST"]["nonzero"]>0 for p in ("real","start","end")),
                    "no SST contrast")


def joint_summary(directory, past):
    """Count a process once. Keep the original paired diagnostics outside the prospective pool."""
    list(published.audit(past, final=True))
    prior = [m for batch in ("trial","trial_extra","expand") for m in published.read(past,batch,"metrics")
             if m["role"]=="new_weather_process" and m["qc"]=="passed"]
    current = published.read(directory,"expand","metrics")
    days = list(dict.fromkeys(m["cycle"] for m in prior))
    new_days = list(dict.fromkeys(m["cycle"] for m in current))
    require(len(days)==27 and not set(days).intersection(new_days), "unexpected overlap or prior count")
    _, combined = scores.differences(prior+current,days+new_days)
    return combined


def transfer_scores(day, extra, metrics):
    """Check common stations, time, distances and the unaltered primary fallback for the second panel."""
    valid = None
    for arm in ARMS:
        samples = [p for p in extra if p["arm"]==arm]
        ids = {p["station"] for p in samples}
        require(ids<=set(source.EXTRA) and len(ids)==len(samples), "invalid transfer station")
        reference = set()
        for p in samples:
            stamp = datetime.strptime(day,"%Y%m%d")+timedelta(hours=3)
            offset = float(p["offset_minutes"])
            require(p["cycle"]==day and stamp.isoformat()==p["wrf_utc"] and abs(offset)<=10 and
                    datetime.fromisoformat(p["obs_utc"])==stamp+timedelta(minutes=offset)
                    and 0<=float(p["distance_km"])<=24, "bad transfer time or distance")
            reference.add(tuple(p[k] for k in ("station","obs_utc","row","col","lat","lon","obs_C","obs_m_s")))
        if valid is None:
            valid = reference
        require(reference==valid,"transfer stations not aligned")
        row, = [m for m in metrics if m["arm"]==arm]
        require(row["qc"]=="passed" and int(row["paired"])==int(row["stations"])==len(ids)
                and int(row["planned"])==len(source.EXTRA) and
                int(row["unpaired"])==len(source.EXTRA)-len(ids),"wrong transfer counts")
        for u in ("C","m_s"):
            score = published.rmse(samples,"wrf_"+u,"obs_"+u)
            actual = row["rmse_"+u]
            require((score=="" and actual=="") or (actual and score==Decimal(actual)), "wrong transfer score")
    def forecasts(arm):
        return {p["station"]:(p["wrf_C"],p["wrf_m_s"]) for p in extra if p["arm"]==arm}
    require(forecasts("single")==forecasts("platform"), "transfer fallback changed")


def secondary_differences(rows, days):
    deltas, summary = scores.differences([dict(m, rmse_K="") for m in rows], days)
    for d in deltas:
        del d["delta_K"]
    return deltas,[r for r in summary if r["metric"]!="rmse_K"]


def validate(directory, *, partial=False):
    days = selections(directory)
    require(len(days)==3 or (partial and len(days)>0), "incomplete 2024 cohort")
    details = load(directory/"expand_runs.json")
    require(tuple(details)==days,"inconsistent published dates")
    panels = {}
    for name in ("expand_pairs","expand_sst_pairs","expand_metrics","extra_pairs","extra_metrics","sites","native","buoy_coverage"):
        panels[name] = read(directory/(name+".csv"))
        require(all(p["cycle"] in days for p in panels[name]),"unregistered date")
    buoys = {p["key"] for p in load(directory/"inventory.json") if p["status"]=="AVAILABLE"}
    for day in days:
        info = details[day]
        verify_native(day,info,directory)
        rows = {name:[p for p in data if p["cycle"]==day] for name,data in panels.items()}
        require(all(p["station"] in buoys for p in rows["expand_sst_pairs"]), "invalid NDBC archive")
        receipt, = rows["native"]
        trial = info["cases"]["trial"]["vs_single"]
        require(receipt["candidate"]=="TRIAL_AVAILABLE" and receipt["default"]=="original_GFS"
                and all(receipt[k]=="False" for k in ("recommended","downstream_labels_used","adopted"))
                and receipt["handoff_verified"]=="True" and receipt["delivery_changes"]=="0"
                and receipt["baseline_stages"]==receipt["real_wrf_pairs"]=="5"
                and int(receipt["support"])==info["support"] and int(receipt["passed_buoys"])==info["buoy_count"]
                and int(receipt["trial_sst_changed"])==trial["real"]["SST"]["nonzero"]
                and int(receipt["trial_T2_changed"])==trial["end"]["T2"]["nonzero"], "wrong completion receipt")
        coverage = rows["buoy_coverage"]
        require([r["station"] for r in coverage]==source.history.SITES and
                {r["station"] for r in coverage if r["status"]=="matched"}
                =={r["station"] for r in rows["expand_sst_pairs"]} and
                {r["station"] for r in coverage if r["status"]!="missing_archive"}==buoys,
                "inconsistent NDBC sampling")
        published.validate_cycle(day,info,rows["expand_pairs"],rows["expand_sst_pairs"],rows["expand_metrics"])
        transfer_scores(day,rows["extra_pairs"],rows["extra_metrics"])
        for label, sites in (("expand",wa.SITES),("extra",source.EXTRA)):
            ledger = [p for p in rows["sites"] if p["group"]==label]
            require(tuple(p["station"] for p in ledger)==tuple(sites), "changed site ledger")
            used = {p["station"] for p in rows[label+"_pairs"] if p["qc"]=="passed"}
            require(used=={p["station"] for p in ledger if p["status"]=="matched"},"wrong site coverage")
    for label, fn in (("expand",scores.differences),("extra",secondary_differences)):
        deltas, summary = fn(panels[label+"_metrics"],days)
        equal_rows(directory, label+"_deltas",deltas)
        equal_rows(directory, label+"_summary",summary)
    equal_rows(directory,"prospective",joint_summary(directory,run.OLD.DOC))
    print(f"{len(days)} W24 cycles checked with each +3 h site panel and all REAL SST pairs.")


def equal_rows(directory, stem, expected):
    require([{k:str(v) for k,v in row.items()} for row in expected]==read(directory/(stem+".csv")),
            f"changed published {stem}")


def buoy_ledger(root, day, info, inventory, matched, *, archive=None):
    """Explain all 45 possible buoy matches against the REAL land/ice support."""
    import tarfile
    import numpy as np
    from netCDF4 import Dataset
    if __package__:
        from .wrf_input_audit import nearest
    else:
        from wrf_input_audit import nearest

    start = datetime.strptime(day,"%Y%m%d")
    with tarfile.open(root/day/"review/model/run.tar", "r:") as tar:
        raw = tar.extractfile("single/wrfinput_d01").read()
    require(hashlib.sha256(raw).hexdigest()==info["cases"]["single"]["sha256"]["wrfinput_d01"],
            "unexpected REAL data")
    with Dataset("real",memory=raw) as ds:
        frame = {k:wa.numeric(ds[k],0) for k in ("XLAT","XLONG","LANDMASK","LAKEMASK","SEAICE","SST")}
    path = root/"sst"/info["origin"]["source"].split("/")[-1]
    run.pin(path,info["origin"]["sha256"])
    peer, ice = wa.lookup_day(path,start-timedelta(days=16),frame)
    ocean = ((frame["LANDMASK"]==0) & (frame["LAKEMASK"]==0) & (frame["SEAICE"]==0)
             & np.isfinite(peer) & ~(ice>0))
    for row in inventory:
        site = row["key"]
        reason = "missing_archive"
        if row["status"] == "AVAILABLE":
            lon,lat,obs,offset = source.history.buoy((archive or root)/"verification"/(site+".nc"),[start])
            point = nearest(frame,lon,lat)
            if point is None:
                reason = "distance"
            elif not np.isfinite(obs[0]):
                reason = "missing_observation"
            elif not ocean[point[:2]]:
                reason = "support"
            else:
                reason = "matched"
                pair, = [r for r in matched if r["station"]==site]
                require((int(pair["row"]),int(pair["col"]))==point[:2] and
                        float(pair["observed_K"])==obs[0] and int(pair["offset_seconds"])==offset[0]
                        and float(pair["single_K"])==frame["SST"][point[:2]], "wrong REAL buoy value")
        yield dict(cycle=day,station=site,status=reason)


def native_receipt(root, day, info):
    folder = root/day/"review"
    delivered = load(folder/"delivery.json")
    decision = delivered["review"]
    handoff = load(folder/"writeback/handoff.json")
    outcome = load(folder/"metrics/platform.json")
    verdict = decision["checks"]["GFS"]
    require(not verdict["recommended"] and verdict["status"]=="TRIAL_AVAILABLE"
            and decision["lock_sha256"]==run.LOCK_HASH and not decision["downstream_observations_used"]
            and decision["initial_sha256"]==delivered["native_sha256"] and decision["changed_cells"]==0
            and not outcome["adopted"] and outcome["prior_solve"] is None
            and handoff["status"]=="PROJECT_UPDATED" and handoff["native_writeback_verified"]
            and not handoff["native_model_executed"], "unexpected review, handoff or execution")
    run.pin(folder/"delivery.json", outcome["delivery_sha256"])
    run.pin(folder/"project.zip", info["project_sha256"])
    run.pin(folder/"trial_only_sst.nc", info["trial_only_sha256"])
    for receipt, location in zip(info["guests"], ("single","review/model","trial/model"), strict=True):
        log = root/day/location/"run.log"
        run.pin(log,receipt["log_sha256"])
        lines = log.read_text(errors="replace").splitlines()
        first = location=="single"
        names = ("geogrid.exe","ungrib.exe","metgrid.exe","real.exe","wrf.exe") if first else ("real","wrf")
        require(lines.count("GUEST_EXIT=0")==1 and all(lines.count("Completed "+n)==receipt["real_wrf_runs"]
                for n in names), "invalid native completion markers")
    return dict(cycle=day, candidate=verdict["status"], recommended=verdict["recommended"],
                downstream_labels_used=decision["downstream_observations_used"],
                default=decision["default"], adopted=outcome["adopted"], delivery_changes=decision["changed_cells"],
                handoff_verified=handoff["native_writeback_verified"], native_input_sha256=delivered["native_sha256"],
                delivery_sha256=outcome["delivery_sha256"], handoff_sha256=wa.sha(folder/"writeback/handoff.json"),
                support=info["support"], trial_sst_changed=info["cases"]["trial"]["vs_single"]["real"]["SST"]["nonzero"],
                trial_T2_changed=info["cases"]["trial"]["vs_single"]["end"]["T2"]["nonzero"],
                baseline_stages=5, real_wrf_pairs=info["new_solver_runs"], passed_buoys=info["buoy_count"])


def recheck(root, directory):
    """Re-read WRF arrays and GHCNh archives after the four solutions. No selection logic."""
    from wrf_new_sites import fields, SITES
    require(tuple(SITES)==source.EXTRA,"changed transfer station list")
    run.labels(root)
    for file in (root/"weather.json",root/"origins.json",root/"verification/inventory.json",
                 root/"runner/templates.json"):
        run.keep(directory/file.name,file.read_bytes())
    days = selections(directory)
    require(bool(days),"no native run to audit")
    details = load(directory/"expand_runs.json")
    original = read(directory/"expand_pairs.csv")
    sites, pairs, metrics, water, receipts = [], [], [], [], []
    archive = {}
    for station in (*wa.SITES,*source.EXTRA):
        path = root/f"GHCNh_{station}_2024.psv"
        archive[station] = wa.observations(path, station,datetime(2024,1,1),datetime(2024,12,31,23))["passed"]
    for day in days:
        info = details[day]
        verify_native(day, info, directory)
        stamp = datetime.strptime(day,"%Y%m%d")+timedelta(hours=3)
        frames = fields(root,day,stamp,info,None)
        receipts.append(native_receipt(root,day,info))
        water.extend(buoy_ledger(root,day,info,load(directory/"inventory.json"),
                                 [r for r in read(directory/"expand_sst_pairs.csv") if r["cycle"]==day]))
        for group, stations in (("expand",wa.SITES),("extra",source.EXTRA)):
            for station in stations:
                target = wa.nearest_observation(archive[station],stamp)
                data = {a:wa.pair(f,stamp,target) for a,f in frames.items()} if target is not None else {}
                status = "missing_observation" if target is None else "unmatched"
                if data and all(data.values()):
                    require(len({(p["row"],p["col"]) for p in data.values()})==1,"different cells")
                    status = "matched"
                    for arm, row in data.items():
                        if group=="extra":
                            pairs.append(dict(cycle=day, role=info["role"], arm=arm, station=station, qc="passed", **row))
                        else:
                            item, = [p for p in original if p["arm"]==arm and p["station"]==station and
                                     p["cycle"]==day and p["qc"]=="passed"]
                            require(all(item[k]==str(v) for k,v in row.items()), "original panel mismatch")
                sites.append(dict(cycle=day, group=group, station=station, status=status))
        for arm in ARMS:
            sample = [p for p in pairs if p["cycle"]==day and p["arm"]==arm]
            metrics.append(dict(cycle=day,role=info["role"],arm=arm,
                                **wa.summarize(day,"passed",sample,len(source.EXTRA))))
    deltas, summary = secondary_differences(metrics,days)
    for name, table in (("extra_pairs",pairs), ("extra_metrics",metrics), ("sites", sites),
                        ("buoy_coverage",water), ("native",receipts),
                        ("extra_deltas",deltas), ("extra_summary",summary),
                        ("prospective",joint_summary(directory,run.OLD.DOC))):
        dest = directory/(name+".csv")
        if dest.exists():
            raise FileExistsError(dest)
        wa.write_rows(dest, table)
    # The reused renderer's original W23 cohort caption does not describe this year.
    svg = directory/"expand_rmse.svg"
    caption = run.replace_once(svg.read_text("utf8"), "Third cohort,", "2024,")
    svg.write_text(caption,encoding="utf8",newline="\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",nargs="?",type=Path,default=source.DOC)
    parser.add_argument("--native-root",type=Path,help="augment a fresh report using local raw archives")
    parser.add_argument("--partial",action="store_true",help="allow a prefix for checks during the queue")
    opts = parser.parse_args()
    if opts.native_root is not None:
        recheck(opts.native_root,opts.directory)
    validate(opts.directory,partial=opts.partial)
