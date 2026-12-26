"""Contrast the two alternative atmospheric grids with the published SWAT4 point pilot."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from swat6_area import (ARCHIVED, ARMS, DRY, HUC, ROOT, SITE, SPECIES, digest, rows,
                        score_basin, table, parse_annual)
from swat_native import ENGINE


def differences(left, right):
    if (not left.index.equals(right.index) or left.index.has_duplicates
            or not left[["eligible","observed"]].equals(right[["eligible","observed"]])):
        raise ValueError("Discharge pairs or dates changed")
    daily=(right[list(ARMS)]-left[list(ARMS)]).abs()
    if not np.isfinite(daily.to_numpy()).all():
        raise ValueError("Nonfinite simulation")
    return daily


def report(previous, work, output):
    output.mkdir(exist_ok=True,parents=True)
    base="point_particle"
    roots={base:previous/"tdep-run",**{k:work/k for k in DRY}}
    runs, scores, forcing=[],[],[]
    daily={}
    for label, folder in roots.items():
        where=folder/"swat"/HUC
        observed=folder/"usgs"/(SITE+".2020.csv")
        binding=json.loads((folder/"usgs"/(SITE+".2020.reach.json")).read_bytes())
        link=(SITE,int(binding["comid"]),int(binding["channel"]))
        values,verified=score_basin(folder,HUC,link,year=2020,verify_pairs=True)
        evidence=rows(ARCHIVED/"2020/receipts.csv" if label==base else where/"receipts.csv")
        records={r["arm"]:r for r in evidence if r["huc"]==HUC}
        for v in values:
            scores.append(dict(scenario=label,**v))
        for current in verified:
            record=records[current["arm"]]
            wd=where/current["run"]
            if (record["engine_sha256"]!=ENGINE or digest(observed)!=record["observations_sha256"]
                    or digest(where/"policy/decisions.json")!=record["policy_sha256"]
                    or digest(wd/"atmo.cli")!=record["atmo_sha256"]
                    or digest(folder/"basins"/(HUC+".zip"))!=record["project_sha256"]
                    or any(current[k]!=record[k] for k in ("flow_sha256","LSU_sha256","log_sha256"))
                    or current["exit"] or any(b"successfully completed" not in path.read_bytes().lower()
                                             for path in (wd/"success.fin",where/(current["run"]+".log")))):
                raise ValueError("Invalid native receipt")
            runs.append(dict(scenario=label,**current,project_sha256=record["project_sha256"],
                             policy_sha256=record["policy_sha256"],atmo_sha256=record["atmo_sha256"]))
        first,last,stations,_=parse_annual((where/"single/atmo.cli").read_bytes())
        if (first,last)!=(1960,2020) or len(stations)!=20:
            raise ValueError("Invalid calendar")
        for key,v in stations.items():
            forcing.append(dict(scenario=label,zone=key,**{k:v[k][-1] for k in SPECIES}))
        daily[label]=pd.read_csv(where/"pairs.csv",index_col="date",parse_dates=["date"])
    if any(len({r[k] for r in runs})!=1 for k in ("observations_sha256","policy_sha256","engine_sha256")):
        raise ValueError("Common inputs changed")
    pairs=[]
    for a,b in ((base,"area_particle"),("area_particle","area_total"),(base,"area_total")):
        delta=differences(daily[a],daily[b])
        for arm in ARMS:
            left,right=[next(r for r in scores if r["scenario"]==s and r["arm"]==arm) for s in (a,b)]
            pairs.append(dict(reference=a,trial=b,arm=arm,days=len(delta),
                              unequal_days=int((delta[arm]>0).sum()),max_abs_change=float(delta[arm].max()),
                              delta_rmse=right["rmse"]-left["rmse"],
                              delta_abs_peak=abs(right["peak_error_m3s"])-abs(left["peak_error_m3s"])))
    table(output/"comparisons.csv",pairs)
    table(output/"receipts.csv",runs)
    table(output/"scores.csv",scores)
    table(output/"atmosphere.csv",forcing)
    shutil.copyfile(work/"zonal.csv",output/"zonal.csv")
    for label in roots:
        by_arm={s["arm"]:s for s in scores if s["scenario"]==label}
        print(label,sorted(by_arm,key=lambda arm:by_arm[arm]["rmse"]),
              by_arm["delivered"]["rmse"],by_arm["delivered"]["rmse"]-by_arm["single"]["rmse"])
    print([r for r in pairs if r["arm"]=="delivered"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous",type=Path)
    p.add_argument("work",type=Path)
    p.add_argument("--out",type=Path,default=ROOT)
    args=p.parse_args()
    report(args.previous,args.work,args.out)
