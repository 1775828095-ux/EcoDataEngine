"""Trace the decision for a July-June PM2.5 case without reselecting from external scores."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from pm25_midyear8 import ROOT, read_monitor, match
from pm25_replay6 import paired_regimes, evaluate_arm


def run(prior, extra, dest):
    roster = pd.read_csv(ROOT/"known/roster.csv").query("year==2022 and site==16")
    fingerprints=json.loads((ROOT/"known/sources.json").read_bytes())
    rows = pd.concat([read_monitor(folder/f"daily_88101_{year}.zip",year,roster.aqs,
                                   fingerprints[str(year)]["sha256"])
                      for year, folder in [(2021,extra),(2022,prior)]])
    frame, _ = match(rows,roster,2022,16)
    if frame.attrs["sites"][0][0] != 210930006:
        raise ValueError("Wrong station")
    original=paired_regimes.evaluate
    out={}
    def capture(*args,**kwargs):
        report, product=original(*args,**kwargs)
        for item in ("pm25_state","verdict","initial_partition","frozen_tree","three_way_confirmation",
                     "active_candidates_on_confirmation","pruned_log","delivery_review","group_delivery_status"):
            out[item]=report.get(item)
        out["approved"]=bool(product)
        return report,product

    with patch.object(paired_regimes,"evaluate",capture):
        _, (result,) = evaluate_arm([frame],"auto","combined")
    out["confirmation_delivery"]=result["confirmation"]
    out["external_delivery"]=result["default_rule"]
    out["periods"]={}
    for name,period in zip(("fit","development","confirmation","external"),
                           (frame.iloc[:60],frame.iloc[60:-120],frame.iloc[-120:-60],frame.iloc[-60:])):
        error=period.observed-period.background
        out["periods"][name]=dict(n=len(period),start=str(period.grid_time.iloc[0].date()),
            end=str(period.grid_time.iloc[-1].date()),rmse=np.sqrt((error**2).mean()),
            mean_residual=error.mean(),negative=int((error<0).sum()),positive=int((error>0).sum()))
    dest.write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False,
                               default=lambda value:value.item())+"\n",encoding="utf8",newline="\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for item in ("prior","extra","dest"):
        parser.add_argument(item,type=Path)
    run(**vars(parser.parse_args()))
