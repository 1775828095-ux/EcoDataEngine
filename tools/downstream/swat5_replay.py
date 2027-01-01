"""Next three upstream-exposed sites in the archived 2014 time order, scored on 2015."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import pandas as pd

from swat_historical_transfer import (CALENDAR, CASES, REFERENCE, digest, extract,
                                      freeze, prepare_basin, report, run_case, upstream_proxy)

NEXT = ("07020003","07130006","07130002")


def roster(prior):
    rows = pd.read_csv(CALENDAR/"2014/rain_vs_flow.csv",dtype={"huc":str,"site":str})
    rows = rows.loc[rows.upstream_changes.gt(0), ["huc","site"]].copy()
    def seconds(h):
        return json.loads((prior/"independent/swat"/h/"single.json").read_bytes())["seconds"]
    rows["seconds"] = rows.huc.map(seconds)
    queue = rows.sort_values(["seconds","huc"])
    if (len(queue)!=12 or tuple(queue.huc.iloc[:9])!=CASES+NEXT or queue.site.duplicated().any()):
        raise ValueError("Different cohort or time order")
    return queue.iloc[6:9].copy()


def prepare(data, prior, source, out):
    out.mkdir(exist_ok=True,parents=True)
    registered = roster(prior)
    lock = out/"register.csv"
    if lock.exists() and lock.read_text(encoding="utf8") != registered.to_csv(index=False,lineterminator="\n"):
        raise ValueError("Roster changed")
    if not lock.exists():
        freeze(lock,registered.to_csv(index=False,lineterminator="\n").encode())
    protocol = json.loads((CALENDAR/"protocol.json").read_bytes())
    source_hash = digest(source)
    if source_hash != protocol["sha256"]:
        raise ValueError("GHCN archive changed")
    future = extract(source,2015,2015)
    zones = pd.read_csv(CALENDAR/"2014/zone_audit.csv", dtype={"huc":str,"zone":str})
    records = []
    for h in NEXT:
        chosen = zones.loc[zones.huc.eq(h)]
        records.extend(prepare_basin(data,prior,out,h,chosen,future,source_hash))
        print(h,"2014 reproduced and 2015 frozen",flush=True)
    folder = out/"audit/2015"
    folder.mkdir(parents=True,exist_ok=True)
    df = pd.DataFrame(records)
    for name, table in (("zone_audit",df),("upstream_proxy",upstream_proxy(df))):
        freeze(folder/(name+".csv"), table.to_csv(index=False,lineterminator="\n").encode())
    summary = dict(year=2015, historical_diagnostic=True, refitted=False, ghcn_sha256=source_hash,
                   source_year=2014, zone_sha256=digest(folder/"zone_audit.csv"),
                   roster_sha256=digest(lock),
                   prior_policy_sha256={h:digest(prior/"independent/swat"/h/"policy/decisions.json")
                                        for h in NEXT},
                   policy_sha256={h:digest(out/"replay/swat"/h/"policy/decisions.json") for h in NEXT})
    freeze(folder/"summary.json",(json.dumps(summary,indent=2)+"\n").encode())


def solve(data, out):
    cases = pd.read_csv(REFERENCE/"cases.csv",dtype=str).set_index("huc8",drop=False)
    lock = json.loads((out/"audit/2015/summary.json").read_bytes())
    register = pd.read_csv(out/"register.csv",dtype=str)
    if (lock["roster_sha256"]!=digest(out/"register.csv") or tuple(register.huc)!=NEXT
            or tuple(register.site)!=tuple(cases.loc[list(NEXT),"station_id"])):
        raise ValueError("Changed enrollment")
    def one(h):
        if digest(out/"replay/swat"/h/"policy/decisions.json") != lock["policy_sha256"][h]:
            raise ValueError("Changed 2015 policy")
        return run_case(data, out/"replay", cases.loc[h].to_dict(), 2015)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for result in pool.map(one, NEXT):
            print(result, "verified", flush=True)



def same_station_review(new_report):
    """Join the preceding six by station and control, keeping the cohort labels."""
    all_sites=[]
    for cohort,folder,ids in (("previous",CALENDAR/"2015",CASES), ("next",new_report,NEXT)):
        def read_csv(stem):
            return pd.read_csv(folder/(stem+".csv"),dtype={"huc":str,"site":str})
        transfer=read_csv("transfer")
        earlier=read_csv("cases")
        receipts=read_csv("receipts")
        if (len(earlier)!=len(ids) or set(earlier.huc)!=set(ids) or
                not earlier.status.eq("verified").all() or not earlier.year.eq(2015).all()):
            raise ValueError("Historical station or date changed")
        for h in ids:
            hrows=transfer[transfer.huc==h]
            checks=receipts[receipts.huc==h]
            if (len(hrows)!=4 or set(hrows.control)!={"single","fixed","uniform","candidate"}
                    or not hrows.upstream_days_2014.gt(0).all() or len(checks)!=5
                    or checks.observations_sha256.nunique()!=1 or checks.policy_sha256.nunique()!=1):
                raise ValueError("Incomplete history or different input bindings")
        result=transfer.merge(earlier[["huc","site","paired_days"]],on=["huc","site"],
                              validate="many_to_one",how="left")
        if result.paired_days.isna().any():
            raise ValueError("Unpaired station")
        all_sites.append(result.assign(cohort=cohort))
    combined=pd.concat(all_sites,ignore_index=True)
    if combined.site.nunique()!=9 or combined.duplicated(["huc","control"]).any():
        raise ValueError("Repeated stations or controls")
    return combined


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("work",type=Path)
    p.add_argument("--prepare",nargs=2,type=Path)
    p.add_argument("--solve",action="store_true")
    p.add_argument("--report",type=Path)
    args=p.parse_args()
    if args.prepare:
        prepare(args.data,*args.prepare,args.work)
    if args.solve:
        solve(args.data,args.work)
    if args.report:
        report(args.data,args.work,args.report,NEXT)
        same_station_review(args.report).to_csv(args.report/"nine_sites.csv",index=False,lineterminator="\n")
