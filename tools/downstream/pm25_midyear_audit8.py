"""Audit the July-June holdouts; no selection or fitting is performed here."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd


def verify(folder):
    samples, reference = [], {}
    for version in ("before","after"):
        base = folder/version
        cases = pd.read_csv(base/"sites.csv",dtype={"aqs":str})
        records = pd.read_csv(base/"daily.csv",dtype={"aqs":str})
        if (cases.aqs.duplicated().any() or cases.groupby("panel").size().to_dict()!={"known":104,"reserve":22}
                or records.duplicated(["aqs","day"]).any() or not records.groupby("aqs").size().eq(60).all()):
            raise ValueError("Invalid midyear inventory")
        used = cases[cases.included].set_index("aqs")
        if set(used.index)!=set(records.aqs):
            raise ValueError("Missing sites or filled exclusions")
        for key, frame in records.groupby("aqs"):
            r=used.loc[key]
            if not (r.days>=250 and r.last_fit<r.confirm<r.first_test<=r.last_test<=f"{r.year}-06-30"
                    and r.first_test==frame.day.min() and r.last_test==frame.day.max()
                    and frame.year.eq(r.year).all() and frame.panel.eq(r.panel).all()
                    and frame["product"].eq(r["product"]).all()):
                raise ValueError("Invalid sample split")
            errors=abs(frame.background-frame.observed)
            allowance=.2*np.maximum(errors,np.sqrt(np.mean(errors**2)))
            np.testing.assert_allclose(frame.allowance,allowance)
            np.testing.assert_array_equal(frame.high,frame.observed>=frame.train_p90)
            np.testing.assert_array_equal(frame.severe,abs(frame.candidate-frame.observed)-errors>allowance)
            np.testing.assert_array_equal(frame.delivered,frame.candidate if r["product"] else frame.background)
        for name,data in {"roster":cases[["panel","year","site","aqs","included","detail","days","last_fit","confirm","first_test","last_test"]], "reference":records[["aqs","day","observed","background",
                "idw","train_p90","high","disagreement","allowance","panel"]]}.items():
            if name in reference:
                pd.testing.assert_frame_equal(reference[name],data,check_exact=True)
            reference[name]=data
        for panel,d in records.groupby("panel"):
            r=used[used.panel==panel]
            base_error=abs(d.background-d.observed)
            for policy in ("background","candidate","delivered"):
                error=abs(d[policy]-d.observed)
                bad=error-base_error>d.allowance
                samples.append(dict(panel=panel,version=version,policy=policy,sites=len(r),days=len(d),
                    high=int(d.high.sum()),first=d.day.min(),last=d.day.max(),
                    rmse=np.sqrt((error**2).mean()),mae=error.mean(),
                    other_bad=int((bad&~d.high).sum()),high_bad=int((bad&d.high).sum()),
                    changed=int((abs(d[policy]-d.background)>1.e-6).sum()),
                    adopted=int(r["product"].sum()),dynamic=int((r["product"] & r.verdict.eq("DYNAMIC_VALIDATED")).sum())))
    return pd.DataFrame(samples)


def plot(folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    data=pd.read_csv(folder/"after/daily.csv",dtype={"aqs":str})
    case=data[data.aqs=="210930006"].sort_values("day")
    dates=pd.to_datetime(case.day)
    diff=abs(case.delivered-case.observed)-abs(case.background-case.observed)
    severe=diff>case.allowance
    if not severe.sum()==17 or not case["product"].all():
        raise ValueError("Case is not the documented uniform delivery")
    fig,(series,risk)=plt.subplots(2,1,figsize=(11.8,6.4),sharex=True,
                                  gridspec_kw={"height_ratios":[1.6,1]})
    fig.subplots_adjust(left=.09,right=.97,bottom=.13,top=.78,hspace=.21)
    fig.text(.09,.923,"PM2.5   /   A lower mean error can hide losses on individual days",
             color="#14384a",fontsize=16,weight="bold")
    fig.text(.09,.862,"AQS 21-093-0006   ·   60 held-out days   ·   RMSE 1.342 → 1.257 µg/m³   ·   17 severe losses",
             fontsize=11,color="#35545b")
    for axis in (series,risk):
        axis.spines[["top","right","left"]].set_visible(False)
        axis.spines["bottom"].set_color("#bdc7cc")
        axis.grid(axis="y",color="#dce4e7",lw=.6)
        axis.set_axisbelow(True)
        axis.tick_params(length=0,pad=6,labelsize=9)
    for key,title,color,style in (("observed","Observed","#112e45","-"),
                                   ("background","Nearest station","#87949c","--"),
                                   ("delivered","Delivered ratio correction","#007661","-")):
        series.plot(dates,case[key],label=title,color=color,lw=1.6,ls=style)
    series.set_ylabel("Daily PM2.5 (µg/m³)")
    series.legend(frameon=False,loc="lower left",bbox_to_anchor=(0,.99),borderaxespad=0,ncol=3)
    risk.bar(dates,diff,color=np.where(severe,"#bf4526",np.where(diff>0,"#a4b3b9","#158877")),width=.8)
    risk.plot(dates,case.allowance,color="#343849",linestyle=":",lw=1.3,label="Existing severity threshold")
    risk.axhline(0,c="#687c80",lw=.65)
    risk.set_ylabel("Absolute error change\n(µg/m³)")
    risk.xaxis.set_major_locator(mdates.DayLocator(interval=7))
    risk.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    risk.set_xlim(dates.min()-pd.Timedelta(days=1),dates.max()+pd.Timedelta(days=1))
    fig.text(.09,.032,"2022 local dates    /    Green = lower error.    Grey = higher error.    Red = increase above the dotted threshold.",
             color="#35545b",fontsize=10)
    fig.savefig(folder/"case.png",dpi=200)
    plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    dest=cli.parse_args().folder
    table=verify(dest)
    table.to_csv(dest/"comparison.csv",index=False,lineterminator="\n")
    plot(dest)
    print(table.round(5).to_string(index=False))
