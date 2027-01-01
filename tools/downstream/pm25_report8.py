"""Reproduce risk movements, the review funnel and the seven fixed ablations."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from pm25_verify8 import ROOT, OUT, DAY, KEY, read


def transitions():
    old = read(ROOT/"pm7/daily.csv",DAY).query("year!=2012").reset_index(drop=True)
    previous = read(OUT/"known/before_daily.csv",DAY)
    revised = read(OUT/"known/after_daily.csv",DAY)
    match=DAY+["aqs","background","observed","allowance","high"]
    for d in [previous, revised]:
        pd.testing.assert_frame_equal(d[match],old[match],check_exact=True)
    errors = old[match].copy()
    report = []
    for version, value in [("pm6",old.previous),("pm7",previous.candidate),("pm8",revised.candidate)]:
        excess = abs(value-old.observed)-abs(old.background-old.observed)
        errors[version]=value
        errors[version+"_severe"]=excess>old.allowance
        errors[version+"_direction"]=np.sign((value-old.background)*(old.observed-old.background)).astype(int)
    errors["pm7_route"]=previous.route
    errors["pm8_route"]=revised.route
    errors["pm7_product"]=previous["product"]
    errors["pm8_product"]=revised["product"]
    for first, second in [("pm6","pm7"),("pm7","pm8")]:
        for band,mask in [("high",errors.high),("other",~errors.high)]:
            x,y=errors.loc[mask,first+"_severe"],errors.loc[mask,second+"_severe"]
            report.append(dict(first=first,second=second,band=band,days=int(mask.sum()),
                changed_before=int((abs(errors[first]-errors.background)[mask]>1.e-6).sum()),
                changed_after=int((abs(errors[second]-errors.background)[mask]>1.e-6).sum()),
                removed=int((x&~y).sum()),retained=int((x&y).sum()),added=int((~x&y).sum())))
    events=errors.loc[errors[["pm6_severe","pm7_severe","pm8_severe"]].any(axis=1)]
    return events,pd.DataFrame(report)


def funnel(frame):
    if frame.loc[~frame.split,"active"].gt(1).any():
        raise ValueError("Two active methods without a split")
    reason=np.select([~frame.split, frame.active.le(1),
                      frame.verdict.eq("KEEP_GLOBAL_DEFAULT"), frame.verdict.eq("FIXED_STRATUM_BETTER"),
                      frame.verdict.eq("GROUP_AUDIT_FAILED"), frame["product"],frame.trial],
                     ["no_split","one_active","global","fixed","risk","dynamic_product","dynamic_trial"],
                     default="other")
    return dict(no_initial=int((~frame.initial).sum()),sites=len(frame),
        **{k:int((reason==k).sum()) for k in
        ("no_split","one_active","global","fixed","risk","dynamic_product","dynamic_trial","other")})


def check_arms(root):
    rows=[]
    expected={("auto",a) for a in ("combined","balanced","random","replacement","rollback","neither")}
    expected.add(("tree","combined"))
    for label in ("known","reserve","repeat"):
        reference=read(OUT/label/"after_sites.csv")
        d=read(root/(label+".csv"),KEY+["mode","arm"])
        if set(zip(d["mode"],d.arm))!=expected:
            raise ValueError("Incomplete comparison")
        for (mode,arm),record in d.groupby(["mode","arm"]):
            g=record.reset_index(drop=True)
            pd.testing.assert_frame_equal(g[KEY],reference[KEY])
            np.testing.assert_array_equal(g.base,reference.base_rmse)
            np.testing.assert_array_equal(g.delivered,np.where(g["product"],g.candidate,g.base))
            np.testing.assert_array_equal(g.bad,np.where(g["product"],g.high_bad+g.other_bad,0))
            if mode=="tree" and not g.origin.eq("local_observable_tree").all():
                raise ValueError("Non-tree proposal in the tree comparison")
            if mode=="auto" and arm=="combined":
                np.testing.assert_array_equal(g.candidate,reference.candidate_rmse)
                np.testing.assert_array_equal(g["product"],reference["product"])
                np.testing.assert_array_equal(g.high_bad+g.other_bad,reference.candidate_severe)
            rows.append(dict(panel=label,mode=mode,arm=arm,n=len(g),
                candidate_rmse=np.sqrt((g.candidate**2).mean()),high=int(g.high_bad.sum()),
                other=int(g.other_bad.sum()),delivered_rmse=np.sqrt((g.delivered**2).mean()),
                product=int(g["product"].sum()),dynamic=int((g["product"]&g.verdict.eq("DYNAMIC_VALIDATED")).sum()),
                trial=int(g.trial.sum()),severe=int(g.bad.sum())))
    return pd.DataFrame(rows)


def graph(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    a = read(OUT/"known/before_sites.csv")
    b = read(OUT/"known/after_sites.csv")
    fig,axes=plt.subplots(1,3,figsize=(13,4.2))
    fig.subplots_adjust(left=.067,right=.985,wspace=.32,top=.77,bottom=.22)
    fig.text(.067,.92,"PM₂.₅    /    Same 104 target stations, 60 future days per station",
             fontsize=15,weight="bold",color="#133644")
    for g,c,label in [(a,"#8c613f","Previous"),(b,"#007962","Revised")]:
        for ax,key in zip(axes[:2],["candidate_rmse","default_rule_rmse"]):
            x=np.sort(g[key]-g.base_rmse)
            ax.step(x,np.arange(1,len(x)+1)/len(x),where="post",color=c,label=label)
            ax.set_xlabel("RMSE minus background (µg/m³)")
    for ax,title in zip(axes[:2],["Frozen candidates","Actual release policy"]):
        ax.axvline(0,ls="--",lw=.8,c="#47636b")
        ax.set_title(title,loc="left",fontsize=11)
        ax.set_xscale("symlog",linthresh=.01)
    axes[0].set_ylabel("Cumulative fraction")
    axes[0].legend(frameon=False,fontsize=9)
    ev=transitions()[0]
    h=ev[~ev.high & (ev.pm7_severe|ev.pm8_severe)].groupby("aqs")[["pm7_severe","pm8_severe"]].sum()
    h=h.sort_values("pm7_severe")
    for i,(col,c) in enumerate(zip(h.columns,["#8c613f","#007962"])):
        axes[2].barh(np.arange(len(h))+.18-.36*i,h[col],height=.33,color=c)
    axes[2].set_yticks(np.arange(len(h)),h.index,fontsize=8)
    axes[2].set_title("Severe candidate errors below P90",loc="left",fontsize=11)
    axes[2].set_xlabel("Station-days")
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(alpha=.15)
    fig.text(.067,.04,"Negative RMSE differences favour the policy. A rejected candidate contributes the background to the release curve.",
             fontsize=9,color="#49636b")
    fig.savefig(path,dpi=210)
    plt.close(fig)


def main(output):
    events, changes=transitions()
    gates=[]
    for label in ("known","reserve","repeat"):
        for stage in ("before","after"):
            gates.append(dict(panel=label,stage=stage,**funnel(read(OUT/label/(stage+"_sites.csv")))))
    for name,d in [("events",events),("movement",changes),("funnel",pd.DataFrame(gates)),
                   ("arms",check_arms(OUT/"ablation"))]:
        d.to_csv(output/(name+".csv"),index=False,lineterminator="\n")
    graph(output/"pm25.png")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    main(cli.parse_args().out)
