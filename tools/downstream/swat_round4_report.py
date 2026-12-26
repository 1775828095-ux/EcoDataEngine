"""Verify the next two previously unrun HUC8s and the separate TDep pilot."""
import argparse
import json
import shutil
from pathlib import Path
import pandas as pd

from swat_round3 import OLD, rows, table, inspect_weather
from swat_native import ENGINE, digest
from swat_tdep_pilot import ARMS, PILOT
from swat_expand import check_frozen, stage
from swat_results import score_basin
from swat_calendar_report import draw

HERE = OLD.parents[1]/"followup"/"swat3"
NEW = ("07080106","07100005")


def roster():
    pool = [r for r in rows(HERE/"screening.csv") if r["outcome"]=="selected" and r["allotted"]=="0"]
    selected = sorted(pool,key=lambda r:(int(r["zip_bytes"]),r["huc"]))[:2]
    prior = rows(OLD/"cases.csv")+rows(HERE/"cases.csv")
    if (tuple(r["huc"] for r in selected)!=NEW or
            set(NEW) & {r["huc8"] for r in prior} or
            {r["site"] for r in selected} & {r["station_id"] for r in prior}):
        raise ValueError("Cohort differs from the previous enrollment queue")
    eligible={r["huc"]:r for r in rows(HERE/"eligible.csv")}
    return [eligible[h] for h in NEW]


def enroll(previous, work):
    selected=roster()
    files=["expand.parquet","usgs/batch/spatial.csv","development_only.parquet"]
    for r in selected:
        files.extend(["basins/"+r["huc"]+".zip","usgs/"+r["site"]+".2019.csv",
                      "usgs/"+r["site"]+".2019.reach.json"])
    for f in files:
        (work/f).parent.mkdir(exist_ok=True,parents=True)
        if not (work/f).exists():
            shutil.copyfile(previous/f,work/f)
        if digest(previous/f)!=digest(work/f):
            raise ValueError("Changed input "+f)
    if (work/'primary.csv').exists() and rows(work/'primary.csv')!=selected:
        raise ValueError("Changed selection")
    table(work/'primary.csv',selected)


def report(parent, out, year):
    work = parent if year==2019 else parent/"tdep-run"
    out.mkdir(parents=True,exist_ok=True)
    scores, receipts, contrasts, series, audits = [],[],[],{},[]
    selected = {r["huc"]:r for r in roster()} if year==2019 else {
        r["huc8"]:r for r in rows(OLD/"cases.csv") if r["huc8"] in PILOT}
    for h, r in selected.items():
        wd=work/"swat"/h
        if year==2019:
            bind=check_frozen(work,h)
            result=work/"expand/results"/h
            if (stage(work,h)!="done" or any(digest(result/f)!=v for f,v in
                    json.loads((result/"complete.json").read_bytes()).items())):
                raise ValueError("Unverified run")
            weather=pd.read_csv(result/"weather_review.csv",dtype={"zone":str,"huc":str})
            audits.extend(inspect_weather(work,h,weather,work/"development_only.parquet"))
        else:
            bind=r["station_id"],int(r["comid"]),int(r["channel"])
            audits.extend(rows(wd/"forcing.csv"))
        values, runs=score_basin(work,h,bind,year=year,verify_pairs=True)
        if year==2019 and not all(v["n"]==int(r["eligible_days"]) for v in values):
            raise ValueError("Changed 2019 eligibility")
        if list(v["arm"] for v in values)!=list(ARMS):
            raise ValueError("Incomplete comparisons")
        for record in runs:
            name=wd/record["run"]
            log=name.with_suffix(".log")
            if record["exit"] or record["engine_sha256"]!=ENGINE or any(
                    b"successfully completed" not in f.read_bytes().lower() for f in (log,name/"success.fin")):
                raise ValueError("Native completion not verified")
            record.update(project_sha256=digest(work/"basins"/(h+".zip")),
                          policy_sha256=digest(wd/"policy/decisions.json"),
                          atmo_sha256=digest(name/"atmo.cli"))
        if year==2020:
            stored=rows(wd/"receipts.csv")
            for current, archived in zip(runs,stored,strict=True):
                if (archived['arm']!=current['arm'] or archived['derived_atmo_sha256']!=current['atmo_sha256']
                        or archived["policy_sha256"]!=current["policy_sha256"]):
                    raise ValueError("Pilot or weather input changed")
                current['original_zip_sha256']=archived['original_zip_sha256']
        series[h]=pd.read_csv(wd/"pairs.csv",parse_dates=["date"],index_col="date")
        scores.extend(values)
        receipts.extend(runs)
        df=pd.DataFrame(values).set_index("arm")
        actual=df.loc["delivered"]
        for k in ARMS[:-1]:
            ref=df.loc[k]
            diff=actual.rmse-ref.rmse
            contrasts.append(dict(huc=h,site=bind[0],control=k,delta_rmse=diff,
                result="tie" if abs(diff)<1.e-9 else "better" if diff<0 else "worse",
                delta_nse=actual.nse-ref.nse,delta_kge=actual.kge-ref.kge,
                delta_abs_pbias_pp=abs(actual.pbias)-abs(ref.pbias),
                delta_abs_peak=abs(actual.peak_error_m3s)-abs(ref.peak_error_m3s),
                delta_abs_lag=abs(actual.peak_lag_days)-abs(ref.peak_lag_days)))
        print(h, actual.n,actual.upstream_changes, actual.changed_flow_days,actual.rmse,flush=True)
    table(out/"comparisons.csv",contrasts)
    table(out/"scores.csv",scores)
    table(out/"receipts.csv",receipts)
    table(out/("weather_paths.csv" if year==2019 else "forcing.csv"),audits)
    if year==2019:
        for name in ("cases","upstream_proxy","weather_review"):
            table(out/(name+".csv"),[row for h in NEW for row in
                  rows(work/"expand/results"/h/(name+".csv"))])
    draw(pd.DataFrame(contrasts),series,str(year) if year==2019 else "2020 EPA TDep sensitivity",
         out,enrolled=len(selected))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent",type=Path)
    p.add_argument("--from-round3",type=Path)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    if args.from_round3:
        enroll(args.from_round3,args.parent)
    if args.out:
        for year in (2020,2019):
            report(args.parent,args.out/str(year),year)
