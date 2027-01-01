"""Rebuild score tables and check the raw controls, station separation and actual release."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2] / "docs/validation/downstream/followup"
DATA = ROOT / "pm7"
KEY = ["year", "site"]
DAY = KEY + ["day"]


def read(path, keys=KEY):
    options = {"float_precision":"round_trip"} if int(pd.__version__.split(".")[0]) < 3 else {}
    data = pd.read_csv(path, dtype={"aqs": str}, **options)
    if data.duplicated(keys).any():
        raise ValueError("Duplicate observations")
    return data.sort_values(keys).reset_index(drop=True)


def build(current, other, other_control):
    old = read(DATA/"attribution.csv", DAY)
    ref = read(ROOT/"pm6/after.csv")
    new = read(current/"sites.csv")
    out = read(current/"daily.csv", DAY)
    if (current/"roster.csv").read_bytes() != (ROOT/"pm6/roster.csv").read_bytes():
        raise ValueError("Historical panel changed")
    if json.loads((current/"sources.json").read_bytes()) != json.loads((ROOT/"pm6/sources.json").read_bytes()):
        raise ValueError("Historical input file changed")
    controls = KEY + ["review_global", "review_fixed", "base_rmse", "idw_rmse"]
    pd.testing.assert_frame_equal(ref[controls],new[controls],check_exact=True)
    for name in ("sources.json","roster.csv"):
        exact = (other/name).read_bytes()
        if exact != (other_control/name).read_bytes():
            raise ValueError("Extra station panel changed")
        (DATA/("unused_"+name)).write_bytes(exact)
    extra = read(other/"sites.csv")
    control = read(other_control/"sites.csv")
    pd.testing.assert_frame_equal(extra[controls+["key"]],control[controls+["key"]],check_exact=True)
    pd.concat([new,extra],ignore_index=True).to_csv(DATA/"sites.csv", index=False,lineterminator="\n")
    control.to_csv(DATA/"unused_control.csv",index=False,lineterminator="\n")
    old_more = read(other_control/"daily.csv",DAY)
    new_more = read(other/"daily.csv",DAY)
    if old_more["product"].any():
        raise ValueError("Review actual reference delivery")
    kept = DAY+["aqs","observed","background","idw","train_p90","large_gap","high","allowance"]
    joined = []
    for baseline, revised in [(old.rename(columns={"after_candidate":"candidate"}),out), (old_more,new_more)]:
        pd.testing.assert_frame_equal(baseline[kept],revised[kept],check_exact=True)
        pairs = revised[kept+["candidate","route","delivered","product"]].copy()
        pairs["previous"] = baseline.candidate
        joined.append(pairs)
    pd.concat(joined,ignore_index=True).to_csv(DATA/"daily.csv",index=False,lineterminator="\n")


def summary(folder=DATA):
    obs = read(folder/"daily.csv", DAY)
    sites = read(folder/"sites.csv")
    triples = pd.concat([read(ROOT/"pm6/roster.csv",KEY+["role"]),
                         read(folder/"unused_roster.csv",KEY+["role"])])
    if not triples.aqs.is_unique or triples.duplicated(["latitude","longitude"]).any():
        raise ValueError("Reused station")
    targets = triples.query("role=='target'").sort_values(KEY)
    if (not obs.groupby(KEY).size().eq(60).all() or not obs.groupby(KEY).aqs.nunique().eq(1).all()
            or not obs.groupby(KEY).aqs.first().equals(targets.set_index(KEY).aqs)
            or not obs.groupby(KEY).day.min().equals(targets.set_index(KEY).first_evaluation)
            or not obs.high.equals(obs.observed.ge(obs.train_p90))):
        raise ValueError("Station, date or peak annotation mismatch")
    for field in ("observed","background","idw","candidate","previous","delivered","train_p90"):
        if not np.isfinite(obs[field]).all() or not obs[field].ge(0).all():
            raise ValueError("Invalid concentration")
    orig = obs.background - obs.observed
    allowance = .2*np.maximum(orig.abs(),np.sqrt((orig**2).groupby([obs.year,obs.site]).transform("mean")))
    np.testing.assert_allclose(allowance,obs.allowance,rtol=1e-12,atol=0)
    wanted = sites.set_index(KEY)
    if (not obs.groupby(KEY)["product"].first().equals(wanted["product"])
            or not obs.groupby(KEY)["product"].nunique().eq(1).all()
            or (sites["product"] & (sites.trial | ~sites.verdict.isin(["DYNAMIC_VALIDATED","UNIFORM_VALIDATED"]))).any()):
        raise ValueError("Approval disagrees with the product")
    np.testing.assert_array_equal(obs.delivered,np.where(obs["product"],obs.candidate,obs.background))
    rows = []
    for col in ("background","idw","previous","candidate","delivered"):
        err = abs(obs[col]-obs.observed)
        severe = err-orig.abs() > allowance
        by = [obs.year,obs.site]
        if col in ("candidate","delivered"):
            prefix = "candidate" if col=="candidate" else "default_rule"
            np.testing.assert_allclose(np.sqrt((err**2).groupby(by).mean()),wanted[prefix+"_rmse"])
            np.testing.assert_array_equal(severe.groupby(by).sum(),wanted[prefix+"_severe"])
        for batch, mask in (("known",obs.year>=2013),("extra",obs.year<2013)):
            for group, sub in (("all",mask),("high",mask & obs.high),("large_gap",mask & obs.large_gap)):
                if not sub.any():
                    continue
                rows.append(dict(batch=batch,group=group,method=col,days=int(sub.sum()),
                                 rmse=np.sqrt((err[sub]**2).mean()),mae=err[sub].mean(),
                                 severe=int(severe[sub].sum()),
                                 changed=int((abs(obs[col]-obs.background)[sub]>1.e-6).sum())))
    return pd.DataFrame(rows)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assemble",nargs=3,type=Path,metavar=("PANEL","EXTRA","EXTRA_CONTROL"))
    args=cli.parse_args()
    if args.assemble:
        build(*args.assemble)
        summary().to_csv(DATA/"summary.csv",index=False,lineterminator="\n")
    result = summary()
    pd.testing.assert_frame_equal(result,pd.read_csv(DATA/"summary.csv"))
    print(result.round(5).to_string(index=False))
