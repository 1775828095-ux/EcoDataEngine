"""Publish replay checksums, concise native evidence and within-basin changes only."""
import argparse
from pathlib import Path
import json
import re

import pandas as pd

from swat_arms import ARMS
from swat_native import ENGINE, digest
from swat_weather import COHORTS


def receipts(work, out, region='mo', *, cohort=None, historical=True):
    runs = []
    cases = COHORTS[region] if cohort is None else cohort
    for huc in cases:
        folder = work/"swat"/huc
        for arm in (("original", *ARMS) if historical else ARMS):
            record = json.loads((folder/(arm+".json")).read_text(encoding="utf8"))
            if not record["success"]:
                raise ValueError("Unfinished scenario")
            if record.get("reused"):
                prior = json.loads((folder/(record["reused"]+".json")).read_text(encoding="utf8"))
                if not prior["success"] or prior["inputs"] != record["inputs"]:
                    raise ValueError("Wrong reuse")
                continue
            source = folder/arm
            log = folder/(arm+".log")
            text = log.read_text(encoding="latin1")
            start, end = (2000,2018) if arm == "original" else (2016,2019)
            annual = (source/"basin_wb_yr.txt").read_text(encoding="ascii").splitlines()
            yrs = [int(r.split()[3]) for r in annual[3:] if r.strip()]
            if not (record["exit"] == 0 and record["inputs"][huc+"_swat.exe"] == ENGINE
                    and record["time_sim"] == ["0",str(start),"0",str(end),"0"]
                    and record["changed_inputs"] == [] and "Execution successfully completed" in text
                    and yrs == list(range(start,end+1)) and "Rev 2024.61.0" in annual[0]
                    and re.search(r"Original Simulation\s+12\s+31\s+"+str(end)+r"\s+Yr", text)):
                raise ValueError(f"Invalid native completion: {huc} {arm}")
            for file, expected in record["outputs"].items():
                if digest(source/file) != expected:
                    raise ValueError("Output changed")
            runs.append(dict(huc=huc,arm=arm,start=start,end=end,annual_rows=len(yrs),
                             command=record["command"][0],exit=record["exit"],engine="2024.61.0",
                             project_sha256=record["archive_sha256"],log_sha256=digest(log),
                             basin_wb_yr_sha256=digest(source/"basin_wb_yr.txt")))
    pd.DataFrame(runs).to_csv(out/"runs.csv",index=False,lineterminator="\n")
    first_delivery = next((r for r in runs if r["arm"] == "delivered"), None)
    selected_run = first_delivery or next(r for r in runs if r["arm"] == "single")
    log = work/"swat"/selected_run["huc"]/(selected_run["arm"]+".log")
    lines = log.read_text(encoding="latin1").splitlines()
    selected = [line.strip() for line in lines if "Revision 61.0" in line or
                "Execution successfully completed" in line or
                re.search(r"Original Simulation\s+12\s+31\s+2019", line)]
    (out/(selected_run["huc"]+"-native.log.txt")).write_text("\n".join(selected)+"\n",encoding="utf8",newline="\n")


def changes(out):
    df = pd.read_csv(out/"metrics.csv",dtype={"huc":str,"site":str})
    summaries = []
    for huc, table in df.groupby("huc"):
        if table.arm.duplicated().any():
            raise ValueError("Duplicate arm")
        scores = table.set_index("arm")
        if set(scores.index) != set(ARMS) or scores.n.nunique() != 1:
            raise ValueError("Incomplete paired metrics")
        selected = scores.loc["delivered"]
        for arm in ("single","fixed","uniform","candidate"):
            base = scores.loc[arm]
            delta = selected.rmse - base.rmse
            summaries.append(dict(huc=huc,site=selected.site,control=arm,
                rmse_class="tie" if abs(delta)<1.e-9 else "better" if delta<0 else "worse",
                delta_rmse=delta,delta_nse=selected.nse-base.nse,delta_kge=selected.kge-base.kge,
                delta_abs_pbias=abs(selected.pbias)-abs(base.pbias),
                delta_abs_peak_error=abs(selected.peak_error_m3s)-abs(base.peak_error_m3s),
                delta_abs_lag=abs(selected.peak_lag_days)-abs(base.peak_lag_days)))
    pd.DataFrame(summaries).to_csv(out/"differences.csv",index=False,float_format="%.9f",lineterminator="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", choices=COHORTS, default="mo")
    parser.add_argument("--work",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args = parser.parse_args()
    receipts(args.work,args.out,args.region)
    changes(args.out)
