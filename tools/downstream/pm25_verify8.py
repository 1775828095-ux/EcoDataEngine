"""Audit matched periods, controls, candidate and delivered risk on all PM2.5 panels."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pm25_verify7 import KEY, DAY, read

ROOT = Path(__file__).resolve().parents[2]/"docs/validation/downstream/followup"
OUT = ROOT/"pm8"


def assemble(folder):
    for old, new, name in [("archive","revised","known"), ("oldreserve","reserve","reserve"),
                           ("extra_ref","extra","repeat")]:
        out = OUT/name
        out.mkdir(exist_ok=True)
        for file in ("sources.json","roster.csv"):
            content = (folder/old/file).read_bytes()
            if content != (folder/new/file).read_bytes():
                raise ValueError("Source or station mismatch")
            (out/file).write_bytes(content)
        for file in ("sites.csv","daily.csv"):
            for phase,sub in [("before",old),("after",new)]:
                (out/(phase+"_"+file)).write_bytes((folder/sub/file).read_bytes())


def statistics(days, sites):
    y = days.observed
    err = abs(days.background-y)
    keys = [days.year,days.site]
    scale = np.sqrt((err**2).groupby(keys).transform("mean"))
    allowance = .2*np.maximum(err,scale)
    np.testing.assert_allclose(days.allowance,allowance,rtol=1e-12,atol=0.)
    if (not days.high.equals(y.ge(days.train_p90)) or not days.groupby(KEY).size().eq(60).all()
            or not days.groupby(KEY)["product"].nunique().eq(1).all()
            or not sites.set_index(KEY)["product"].equals(days.groupby(KEY)["product"].first())):
        raise ValueError("Inconsistent dates, product or high-band label")
    if (sites["product"] & (sites.trial | ~sites.verdict.isin(["UNIFORM_VALIDATED","DYNAMIC_VALIDATED"]))).any():
        raise ValueError("A rejected policy cannot be a default product")
    np.testing.assert_array_equal(days.delivered,np.where(days["product"],days.candidate,days.background))
    results=[]
    for role in ("background","candidate","delivered"):
        val=days[role]
        if not np.isfinite(val).all() or (val<0).any():
            raise ValueError("Invalid concentration")
        delta=abs(val-y)
        bad=delta-err > allowance
        if role!="background":
            prefix="candidate" if role=="candidate" else "default_rule"
            np.testing.assert_array_equal(bad.groupby(keys).sum(),sites[prefix+"_severe"])
            np.testing.assert_allclose(np.sqrt((delta**2).groupby(keys).mean()),sites[prefix+"_rmse"])
        for group,mask in [("all",days.high|~days.high),("high",days.high),("other",~days.high)]:
            if not mask.any():
                continue
            results.append(dict(role=role,band=group,days=int(mask.sum()),
                rmse=float(np.sqrt((delta[mask]**2).mean())),mae=float(delta[mask].mean()),
                severe=int(bad[mask].sum()),changed=int((abs(val[mask]-days.background[mask])>1.e-6).sum())))
    return pd.DataFrame(results)


def summary():
    history=read(ROOT/"pm7/daily.csv",DAY)
    parts,locations=[],[]
    for name in ("known","reserve","repeat"):
        root=OUT/name
        roster=read(root/"roster.csv",KEY+["role"])
        locations.append(roster)
        old=read(root/"before_daily.csv",DAY)
        new=read(root/"after_daily.csv",DAY)
        if name!="reserve":
            released=history[history.year.ge(2013)==(name=="known")].reset_index(drop=True)
            pd.testing.assert_frame_equal(old[DAY+["candidate","delivered"]],released[DAY+["candidate","delivered"]],
                                          check_exact=True)
        keys=DAY+["aqs","observed","background","idw","train_p90","high","large_gap","allowance"]
        pd.testing.assert_frame_equal(old[keys],new[keys],check_exact=True)
        targets=roster.query("role=='target'").set_index(KEY)
        if (not old.groupby(KEY).aqs.first().equals(targets.aqs)
                or not old.groupby(KEY).aqs.nunique().eq(1).all()
                or not old.groupby(KEY).day.min().equals(targets.first_evaluation)):
            raise ValueError("Target station or external evaluation shifted")
        tables=[read(root/(stage+"_sites.csv")) for stage in ("before","after")]
        checks=KEY+["key","review_global","review_fixed","base_rmse","idw_rmse"]
        pd.testing.assert_frame_equal(tables[0][checks],tables[1][checks],check_exact=True)
        for stage,d,s in zip(("before","after"),(old,new),tables):
            stats=statistics(d,s)
            parts.append(stats.assign(panel=name,stage=stage,sites=len(s),
                        dynamic=int((s["product"] & (s.verdict=="DYNAMIC_VALIDATED")).sum()),
                        adopted=int(s["product"].sum())))
    all_sites=pd.concat(locations)
    if all_sites.aqs.duplicated().any() or all_sites.duplicated(["latitude","longitude"]).any():
        raise ValueError("Duplicate station or coordinates")
    return pd.concat(parts,ignore_index=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assemble",type=Path)
    args=parser.parse_args()
    if args.assemble:
        assemble(args.assemble)
        summary().to_csv(OUT/"summary.csv",index=False,lineterminator="\n")
    stats=summary()
    pd.testing.assert_frame_equal(stats,pd.read_csv(OUT/"summary.csv"))
    print(stats.loc[stats.role!="background"].round(5).to_string(index=False))
