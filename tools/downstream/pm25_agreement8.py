"""Frozen controls for the unused July-June triples. No network, no parameter fitting on test days."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd


def run(folder, dest, arm, *, shifted_window=False):
    from pm25_fresh8 import panel
    from pm25_days7 import diagnostic
    from pm25_replay6 import evaluate_arm, paired_regimes
    from ecodata.algorithms import pm25_local

    if (arm=="prior") != (not hasattr(pm25_local, "propose_split")):
        raise ValueError("Select the matching source version for this arm")
    original = paired_regimes.evaluate
    dest.mkdir(exist_ok=False,parents=True)
    cases,days=[],[]
    if shifted_window:
        from pm25_earlier8 import shifted
        cohorts = shifted(folder,dest)
    else:
        cohorts = panel(folder)
    for year, frames, _ in cohorts:
        print(year,len(frames),flush=True)
        for index,frame in enumerate(frames,1):
            records=[]
            def capture(front,station,request,*args,**kwargs):
                if arm != "prior":
                    policy = "agreement" if arm == "agreement" else "repeatable"
                    request = dict(request, pm25_local_policy=policy)
                report, product=original(front,station,request,*args,**kwargs)
                state=report.get("pm25_state") or {}
                if state and bool(state.get("require_live_agreement")) != (arm=="agreement"):
                    raise ValueError("Pilot setting was not frozen")
                records.append(report["confirmation_fingerprint"])
                return report,product

            def inspect(held,candidate,assignments,tree,delivered):
                data=diagnostic(frame,year,index,held,candidate,assignments)
                data["delivered"]=data.candidate if delivered else data.background
                data["product"]=bool(delivered)
                if arm=="agreement":
                    ratio=data.route.str.endswith("/bias.prior_series_ratio")
                    if ((data.candidate-data.background)*(data.idw-data.background)<0)[ratio].any():
                        raise ValueError("Direction constraint not applied")
                days.append(data)

            with patch.object(paired_regimes,"evaluate",capture):
                _,(r,)=evaluate_arm([frame],"auto","combined",trace=inspect)
            if len(records)!=1 or r["candidate"]["severe"]!=days[-1].severe.sum():
                raise ValueError("Mismatched observation cohort")
            cases.append(dict(year=year,site=index,aqs=days[-1].aqs.iloc[0],key=records[0],
                              verdict=r["verdict"],product=r["product"],trial=r["trial"],origin=r["origin"]))
    if not cases:
        print("No eligible triples")
        return
    pd.DataFrame(cases).to_csv(dest/"sites.csv",index=False,lineterminator="\n")
    pd.concat(days,ignore_index=True).to_csv(dest/"daily.csv",index=False,lineterminator="\n")


def compare(folder):
    ref=None
    records=[]
    for arm in ("prior","current","agreement"):
        d=pd.read_csv(folder/arm/"daily.csv",dtype={"aqs":str})
        s=pd.read_csv(folder/arm/"sites.csv",dtype={"aqs":str})
        if s.aqs.duplicated().any() or d.duplicated(["aqs","day"]).any() or not d.groupby("aqs").size().eq(60).all():
            raise ValueError("Unexpected duplicate or date gap")
        aligned=d.merge(s[["aqs","key","product"]],on=["aqs","product"],validate="m:1")
        if len(aligned)!=len(s)*60 or len(d)!=len(aligned):
            raise ValueError("Product mismatch")
        common=aligned[["aqs","day","background","idw","observed","high","allowance","key"]]
        if ref is not None:
            pd.testing.assert_frame_equal(common,ref,check_exact=True)
        ref=common
        np.testing.assert_array_equal(d.delivered,np.where(d["product"],d.candidate,d.background))
        base=abs(d.background-d.observed)
        scale=np.sqrt((base**2).groupby(d.aqs).transform("mean"))
        np.testing.assert_allclose(d.allowance,.2*np.maximum(base,scale))
        for field in ("background","candidate","delivered"):
            err=abs(d[field]-d.observed)
            bad=err-base>d.allowance
            records.append(dict(arm=arm,field=field,targets=len(s),days=len(d),
                rmse=np.sqrt(np.mean(err**2)),mae=err.mean(),other=int((bad&~d.high).sum()),
                high=int((bad&d.high).sum()),approved=int(s["product"].sum()),
                dynamic=int((s["product"]&s.verdict.eq("DYNAMIC_VALIDATED")).sum())))
    return pd.DataFrame(records)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--source",type=Path)
    parser.add_argument("--arm",choices=["prior","current","agreement"])
    parser.add_argument("--shifted",action="store_true")
    args=parser.parse_args()
    if args.arm:
        run(args.source,args.output/args.arm,args.arm,shifted_window=args.shifted)
    else:
        table=compare(args.output)
        table.to_csv(args.output/"scores.csv",index=False,lineterminator="\n")
        print(table.round(5).to_string(index=False))
