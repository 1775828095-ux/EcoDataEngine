"""Descriptive PM2.5 holdout diagnostics for fixed IDW. No selection or parameter fitting."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[2]/"docs/validation/downstream/followup/pm25"


def stratify(frame):
    """Keep the original 60-day site scale for both strata, never recompute it in a subgroup."""
    held = frame.iloc[-60:]
    cutoff = frame.disagreement.iloc[:60].quantile(.75)
    high = held.disagreement.to_numpy() > cutoff
    old = np.abs(held.background.to_numpy() - held.observed.to_numpy())
    new = np.abs(held.idw.to_numpy() - held.observed.to_numpy())
    rms = float(np.sqrt(np.mean(old**2)))
    severe = new-old > .20*np.maximum(old,rms)
    result = []
    for tag, mask in (("high",high), ("other",~high)):
        result.append(dict(band=tag, cutoff=cutoff, days=int(mask.sum()),
                           base_sse=np.sum(old[mask]**2), idw_sse=np.sum(new[mask]**2),
                           severe=int(severe[mask].sum()), improved=int((new[mask]<old[mask]).sum()),
                           worsened=int((new[mask]>old[mask]).sum())))
    return result


def check(rows, source):
    if rows.duplicated(["year","site","band"]).any() or set(rows.band)!={"high","other"}:
        raise ValueError("Repeated or missing disagreement bands")
    table = rows.groupby(["year","site"]).sum(numeric_only=True)
    ref = source[(source["mode"]=="auto") & (source.arm=="combined")].set_index(["year","site"]).sort_index()
    if (not table.index.equals(ref.index) or len(rows)!=2*len(ref)
            or not table.days.eq(60).all() or not table.severe.eq(ref.idw_severe).all()
            or not rows[rows.band=="high"].set_index(["year","site"]).sort_index().days.eq(ref.high_days).all()):
        raise ValueError("Holdout days or severe counts changed")
    for name in ("base","idw"):
        np.testing.assert_allclose(np.sqrt(table[name+"_sse"]/table.days), ref[name+"_rmse"],
                                   rtol=1e-10, atol=1e-10)
    return ref


def summarize(rows, ref):
    summary = []
    for (year, band), group in rows.groupby(["year","band"]):
        n, count = group.days.sum(), group.severe.sum()
        if not (group.days.max() < n):
            raise ValueError("One site accounts for the entire stratum")
        per_site = ref.loc[year]
        delta = per_site.idw_rmse - per_site.base_rmse
        exclude = (count-group.severe)/(n-group.days)
        summary.append(dict(year=year, band=band, sites=(group.days>0).sum(), days=n,
            severe=count, severe_share=count/n, min_excluding_one=exclude.min(),
            max_excluding_one=exclude.max(), base_rmse=np.sqrt(group.base_sse.sum()/n),
            idw_rmse=np.sqrt(group.idw_sse.sum()/n), severe_sites=(group.severe>0).sum(),
            better_sites_full_60=(delta<0).sum(),
            better_with_severe_full_60=((delta<0) & (per_site.idw_severe>0)).sum()))
    return pd.DataFrame(summary)


def plot(rows, ref, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(11,4.8),layout="constrained")
    fig.suptitle("PM2.5    /    Fixed IDW compared with the nearest station", fontsize=15, weight="bold")
    years = [2024,2025,2023,2022]
    for x,year in enumerate(years):
        data = ref.loc[year]
        change = data.idw_rmse - data.base_rmse
        severe = data.idw_severe>0
        pos = x+np.linspace(-.22,.22,len(data))
        for flag, color, label in [(True,"#b54925","At least one severe day"),(False,"#236477","No severe day")]:
            mask = severe==flag
            axes[0].scatter(pos[mask],change[mask],s=25,c=color,alpha=.85,label=label if x==0 else None)
        for band,offset,color,label in [("high",-.16,"#743d88","High disagreement"),
                                        ("other",.16,"#247c70","Other days")]:
            a = rows[(rows.year==year) & (rows.band==band)].iloc[0]
            axes[1].bar(x+offset,a.severe_share*100,width=.29,color=color,label=label if x==0 else None)
            axes[1].plot([x+offset]*2,[a.min_excluding_one*100,a.max_excluding_one*100],c="#182a3e",lw=2)
    axes[0].axhline(0,c="#163342",lw=.8)
    axes[0].set(ylabel="RMSE change (µg/m³)",title="A    Each dot is one target station")
    axes[1].set(ylabel="Severe site-days (%)",title="B    Lines show leave-one-site-out range")
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#d7e1ea",lw=.6)
        ax.spines[["right","top"]].set_visible(False)
        ax.axvline(1.5,c="#92a8b5",ls="--",lw=.8)
        ax.set_xticks(range(4),[f"{y}\n"+("Diagnostic" if i<2 else "New sites") for i,y in enumerate(years)])
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.15),ncol=2,frameon=False,fontsize=9)
    fig.savefig(output,dpi=210)
    plt.close(fig)


def main(folder, dest):
    from check_pm25_transfer import panel, PRIOR, HASHES
    m = [folder/f"daily_81102_{y}.zip" for y in PRIOR]
    p = [folder/f"daily_88101_{y}.zip" for y in HASHES]
    records = []
    for y,frames,_ in panel(m,p):
        for i,frame in enumerate(frames,1):
            records.extend(dict(year=y,site=i,**row) for row in stratify(frame))
    rows = pd.DataFrame(records)
    ref = check(rows,pd.read_csv(HERE/"post-root.csv"))
    grouped = summarize(rows,ref)
    dest.mkdir(parents=True)
    rows.to_csv(dest/"risk_sites.csv", index=False, lineterminator="\n")
    grouped.to_csv(dest/"risk.csv",index=False, float_format="%.8f",lineterminator="\n")
    plot(grouped,ref,dest/"risk.png")
    print(grouped.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder","dest"):
        parser.add_argument(name,type=Path)
    main(**vars(parser.parse_args()))
