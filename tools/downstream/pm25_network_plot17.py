"""Report controls on a common support. No selections are sent back to the model."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pm25_targets17 import DEST, REVISIONS, unchanged
from pm25_temporal_audit import EPS


def outcomes(frame, col):
    test = frame[col] - frame.observed
    error = (frame.background - frame.observed).abs()
    ref = frame.assign(sq=error**2).groupby("aqs").sq.transform("mean")**.5
    excess = test.abs()-error
    severe = excess > .2*np.maximum(error,ref)
    high = frame.high
    change = frame.assign(dsq=test**2-error**2).groupby("aqs").dsq.mean()
    return dict(series=col, stations=len(change), days=len(test), rmse=np.mean(test**2)**.5, mae=test.abs().mean(),
                improved=int((change<0).sum()), unchanged=int((change==0).sum()), degraded=int((change>0).sum()),
                worse_high=int((high & (excess>EPS)).sum()), worse_other=int((~high & (excess>EPS)).sum()),
                severe_high=int((severe & high).sum()), severe_other=int((severe & ~high).sum()))


def analyze(work):
    key = ["year","site","aqs","day"]
    panels = []
    totals, deltas = [], []
    for revision in REVISIONS:
        version = revision[:7]
        path = work/"runs"/version
        windows = json.loads((DEST/"manifest.json").read_bytes())["windows"]
        tables = []
        for year, info in windows.items():
            for site in range(1, info["targets"]+1):
                folder = path/f"{year}-{site}"
                tables.append(pd.read_csv(folder/"daily.csv", dtype={"aqs":str}, float_precision="round_trip"))
        collection = pd.concat(tables, ignore_index=True)
        base = collection.loc[(collection["mode"]=="auto") & (collection.arm=="combined")].set_index(key).sort_index()
        if base.index.has_duplicates or not base.groupby(level="aqs").size().eq(60).all():
            raise ValueError("Duplicate or incomplete days")
        for (mode, arm), sample in collection.groupby(["mode","arm"]):
            sample = sample.set_index(key).sort_index()
            controls = ["background","idw","observed","high","allowance"]
            if not sample[controls].equals(base[controls]):
                raise ValueError("Unmatched arm")
            for col in ["candidate","delivered"]:
                diff = (sample[col]-base[col]).abs() > EPS
                deltas.append(dict(version=version, mode=mode, arm=arm, series=col, changed_days=int(diff.sum()),
                                   changed_stations=int(diff.groupby(level="aqs").any().sum())))
        record = base.reset_index()
        panels.append(record)
        for col in ("background","idw","candidate","delivered"):
            totals.append(dict(version=version,**outcomes(record,col)))
    a,b = panels
    diff = (a.delivered-b.delivered).abs() > EPS
    if not a[key+controls].equals(b[key+controls]):
        raise ValueError("Mismatched revisions")
    columns = key+["route","delivered","high"]
    transitions = a.loc[diff,columns].merge(b.loc[diff,columns],on=key+["high"],suffixes=("_old","_new"),validate="1:1")
    for name, table in (("controls",pd.DataFrame(totals)),("changes",transitions),("sensitivity",pd.DataFrame(deltas))):
        unchanged(DEST/(name+".csv"),table.to_csv(index=False,lineterminator="\n").encode())
    return b


def figure(data, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    labels = {"observed":"Observation","background":"Nearest","idw":"Fixed IDW","delivered":"Default"}
    colors = dict(observed="#142c40",background="#818b96",idw="#cd7925",delivered="#007568")
    fig, axes = plt.subplots(1,3,figsize=(14.6,4.65), gridspec_kw={"width_ratios":[1,1.05,1.05]})
    fig.subplots_adjust(left=.067,right=.98,top=.735,bottom=.215,wspace=.32)
    fig.text(.067,.912,"PM₂.₅   /   New targets on a monitored network",fontsize=17,weight="bold",color="#143646")
    fig.text(.067,.832,"One held-out period per target   ·   60 paired days each   ·   µg/m³",color="#485d6d")
    def delta(col):
        rmse = lambda name: ((data[name]-data.observed)**2).groupby(data.aqs).mean()**.5
        return rmse(col)-rmse("background")
    for name in ("idw","delivered"):
        scores = np.sort(delta(name).to_numpy())
        axes[0].step(scores,np.arange(1,len(scores)+1)/len(scores),where="post",color=colors[name],lw=2,label=labels[name])
    axes[0].set_xscale("symlog",linthresh=.1)
    axes[0].axvline(0,ls=":",color="#8699a1")
    axes[0].set_title(f"All {len(scores)} targets",loc="left",fontsize=11)
    axes[0].set(xlabel="RMSE change vs nearest",ylabel="Cumulative fraction")
    axes[0].legend(frameon=False,loc="upper left",fontsize=8)
    values = delta("delivered")
    for ax,sign,label in zip(axes[1:],(-1,1),("Lower RMSE","Higher RMSE")):
        options = values[values*sign>0]
        if options.empty:
            ax.set_visible(False)
            continue
        site = (options-options.median()).abs().idxmin()
        group = data.loc[data.aqs==site].sort_values("day")
        for col,name in labels.items():
            ax.plot(pd.to_datetime(group.day),group[col],label=name,c=colors[col],
                    lw=1.8 if col in ("delivered","observed") else 1.2,ls="--" if col=="background" else "-")
        ax.set_title(f"{label}   /   {site}",loc="left",fontsize=11)
        ax.set(xlabel=group.day.iloc[0][:4]+"  ·  local date",ylabel="Daily PM₂.₅")
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3,maxticks=6))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.tick_params(axis="x",labelsize=8)
    for ax in axes:
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y",alpha=.18)
    fig.legend(*axes[1].get_legend_handles_labels(),ncols=4,loc="lower center",frameon=False)
    fig.savefig(output,dpi=210)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work",type=Path)
    figure(analyze(cli.parse_args().work),DEST/"transfer.png")
