"""Audit WRF SST solver results and keep engineering replays separate from new cases."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

if __package__:
    from . import wrf_archive as archive, wrf_cycle as cycle, wrf_reviewed as runner
else:
    import wrf_archive as archive, wrf_cycle as cycle, wrf_reviewed as runner


def read_rows(path):
    with path.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def check(scores,pairs,case):
    for m in scores:
        if m["case"]!=case:
            continue
        rows = [r for r in pairs if r["case"]==case and r["qc"]==m["qc"]]
        if int(m["paired"])!=len(rows) or len({r["station"] for r in rows})!=len(rows):
            raise ValueError("missing, extra or duplicate station")
        for unit in ("C","m_s"):
            obs = [float(r["obs_"+unit]) for r in rows]
            wrf = [float(r["wrf_"+unit]) for r in rows]
            if rows:
                error = math.sqrt(sum((a-b)**2 for a,b in zip(obs,wrf))/len(rows))
                if not math.isclose(error,float(m["rmse_"+unit]),abs_tol=5.001e-6):
                    raise ValueError("WRF error does not match raw station predictions")
            elif m["rmse_"+unit]:
                raise ValueError("empty quality row with a score")


def audit_summary(root,day,delivery,evidence,checks):
    reviewed = delivery["review"]
    prior = evidence["prior_solve"] is not None
    if (evidence["changed"] != reviewed["changed_cells"]
            or checks["reviewed_fusion"] != evidence["adopted"]
            or evidence["role"] != reviewed["role"]
            or evidence["role"] != ("new_weather_process" if day in cycle.REVIEW_DAYS else "engineering_replay")
            or not evidence["same_pair_checks"]):
        raise ValueError("case classification or SST adoption mismatch")
    arms = {}
    for key,arm in checks["cases"].items():
        if arm["wrfbdy_changes"] or set(arm["wrflowinp_changes"])-{"SST"}:
            raise ValueError("control variables changed")
        if any(v["changed"] or v["mask_diff"] or v["ice_diff"] for v in arm["sst_transfer"].values()):
            raise ValueError("unexplained SST or mask change")
        if arm["effective"]!={"SST_UPDATE":1,"SST_SKIN":0} or max(arm["wrflowinp_residual_K"])>1e-5:
            raise ValueError("unverified auxiliary forcing")
        digests = {k:v for k,v in arm["sha256"].items() if k.startswith(
            ("wrf","met_em","namelist","exits"))}
        changes = {k:v["nonzero"] for k,v in arm["vs_single"]["end"].items()}
        if key=="platform" and not evidence["adopted"] and any(changes.values()):
            raise ValueError("platform fallback changed physical results")
        arms[key]=dict(exits=arm["exits"],physics=arm["effective"],
                       auxiliary_residual_K=arm["wrflowinp_residual_K"],vs_single_grid_cells=changes,
                       wrfbdy_changes=arm["wrfbdy_changes"],wrflowinp_changes=arm["wrflowinp_changes"],
                       sst_transfer_max_K={k:v["sst_max_abs_K"] for k,v in arm["sst_transfer"].items()},
                       sha256=digests)
    if list(arms)!=list(runner.ARMS[:2] if prior else runner.ARMS):
        raise ValueError("missing or unexpected weather arm")
    gfs = []
    if day in cycle.REVIEW_DAYS:
        for hour in (0,3):
            prefix = f"gfs.t00z.pgrb2.0p25.f{hour:03d}"
            folder = root/day/"forcing"
            info = read_json(folder/(prefix+".json"))
            if (archive.sha(folder/(prefix+".wps.grib2"))!=info["selected_sha256"]
                    or len(info["records"])!=171 or f"/gfs.{day}/00/" not in info["url"]
                    or info["lead_hours"]!=hour):
                raise ValueError("unverified GFS cycle or inputs")
            gfs.append({k:v for k,v in info.items() if k!="records"})
    trial = root/day/"review/trial_only_sst.nc"
    tested = all(x["status"]=="TRIAL_AVAILABLE" for x in reviewed["checks"].values())
    if tested != trial.exists():
        raise ValueError("wrong trial artifact")
    return dict(role=evidence["role"],initial_sha256=reviewed["initial_sha256"],source_dates=reviewed["source_dates"],
                gfs=gfs,reviewed_default=reviewed["default"],supported_cells=reviewed["supported_cells"],
                changed_cells=evidence["changed"],delivery_sha256=reviewed["delivered_sha256"],
                trial_only_sha256=archive.sha(trial) if tested else None,
                solver_archive_sha256=evidence["solver_archive_sha256"],verified_arms=arms,
                platform_score_arm="single" if prior else "platform")


def summarize(root,destination):
    frozen = runner.locked_decision()["decision"]
    summary,pairings = [],[]
    proof = dict(review_sha256=runner.LOCK_SHA256,origins_sha256=archive.sha(runner.PIN),cases={})
    for day in (*cycle.CYCLES,*cycle.REVIEW_DAYS):
        folder = root/day/"review"
        metrics = folder/"metrics"
        evidence = read_json(metrics/"platform.json")
        if (archive.sha(folder/"delivery.json")!=evidence["delivery_sha256"]
                or archive.sha(metrics/"update_metrics.csv")!=evidence["scores_sha256"]
                or archive.sha(metrics/"update.json")!=evidence["evidence_sha256"]):
            raise ValueError("result changed since WRF readback")
        prior = evidence["prior_solve"] is not None
        if prior and (day in cycle.REVIEW_DAYS or evidence["changed"]):
            raise ValueError("a weather event with new inputs needs its own solver run")
        delivery = read_json(folder/"delivery.json")
        if (delivery["review"]["lock_sha256"]!=runner.LOCK_SHA256
                or any(delivery["review"].get(k)!=v for k,v in frozen.items())
                or evidence["reviewed_default"]!=frozen["default"]
                or delivery["review"]["cycle_utc"]!=f"{day[:4]}-{day[4:6]}-{day[6:]}T00:00:00Z"
                or archive.sha(folder/"project.zip")!=delivery["archive_sha256"]):
            raise ValueError("unmatched WRF product")
        scores = read_rows(metrics/"update_metrics.csv")
        pairs = read_rows(metrics/"update_pairs.csv")
        cases = read_json(metrics/"update.json")
        if cases["issues"] or evidence["adopted"] != bool(evidence["changed"]):
            raise ValueError("delivery and physical evidence disagree")
        proof["cases"][day] = audit_summary(root,day,delivery,evidence,cases)
        label = cycle.cycle_label(day)+"_update_"
        ref = [p for p in pairs if p["case"]==label+"single"]
        for arm in (runner.ARMS[:2] if prior else runner.ARMS):
            case = label+arm
            rows = [r for r in pairs if r["case"]==case]
            runner.retro.same_pairs(ref,rows)
            check(scores,pairs,case)
            by_qc = [r for r in scores if r["case"]==case]
            if len(by_qc)!=3 or {r["qc"] for r in by_qc}!={"passed","blank","additional_good"}:
                raise ValueError("unexpected quality partition")
            for record in by_qc:
                summary.append(dict(cycle=day,role=evidence["role"],arm=arm,
                                    platform_input=evidence["reviewed_default"],
                                    platform_score_arm="single" if prior else "platform",
                                    platform_changed=evidence["changed"],reused_existing_run=prior,
                                    **record))
            pairings.extend(dict(cycle=day,arm=arm,**r) for r in rows)
    destination.mkdir(exist_ok=True,parents=True)
    archive.write_rows(destination/"platform_metrics.csv",summary)
    archive.write_rows(destination/"platform_pairs.csv",pairings)
    (destination/"platform_runs.json").write_text(
        json.dumps(proof,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")
    plot(summary,destination/"platform_comparison.svg")


def plot(summary,out):
    import matplotlib.pyplot as plt
    import numpy as np

    days = list(cycle.REVIEW_DAYS)
    data = {(r["cycle"],r["arm"]):r for r in summary if r["cycle"] in days and r["qc"]=="passed"}
    fig,axes = plt.subplots(1,2,figsize=(11.4,3.8))
    fig.subplots_adjust(left=.105,bottom=.215,right=.97,top=.73,wspace=.26)
    fig.text(.035,.88,"WRF  |  Three held-out cycles, +3 h",fontsize=16,weight="bold",color="#122f40")
    fig.text(.035,.802,"RMSE on matched coastal station observations   /   Same model configuration for all runs",
             color="#506274",fontsize=10)
    for ax,field,title in zip(axes,("rmse_C","rmse_m_s"),("2 m air temperature (°C)","10 m wind speed (m/s)")):
        for arm,offset,colour,legend in zip(runner.ARMS,(-.22,0,.22),("#6b7f91","#d09a4f","#027e67"),
                                             ("GFS","Fixed 50:50","Platform delivery")):
            values = [float(data[d,arm][field]) if data[d,arm][field] else np.nan for d in days]
            bars = ax.bar(np.arange(len(days))+offset,values,.203,color=colour,label=legend)
            ax.bar_label(bars,fmt="%.3f",fontsize=7,padding=2)
        ax.set_xticks(np.arange(len(days)),[f"{d[:4]}-{d[4:6]}-{d[6:]}" for d in days])
        ax.set_ylabel(title)
        ax.tick_params(labelsize=9,length=0,pad=5)
        ax.margins(y=.22)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.yaxis.grid(color="#dbe6e8",linewidth=.65)
    handles,labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,loc="lower center",frameon=False)
    with plt.rc_context({"svg.hashsalt":"wrf-review"}):
        fig.savefig(out,metadata={"Date":None})
    plt.close(fig)
    out.write_text("\n".join(r.rstrip() for r in out.read_text(encoding="utf8").splitlines())+"\n",
                   encoding="utf8",newline="\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("destination",type=Path)
    args=parser.parse_args()
    summarize(args.root,args.destination)
