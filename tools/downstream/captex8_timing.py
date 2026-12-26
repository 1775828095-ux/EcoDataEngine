"""Audit paired CAPTEX concentration windows, detection, peak magnitudes and timing."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]/"docs/validation/downstream/followup"
ARMS = ["grid", "blend", "reviewed"]
KEY = ["station", "start_utc", "hours"]
LABELS = ["Grid", "Equal weights", "Reviewed"]
COLORS = ["#64748b","#d97706","#007661"]


def pairs(release):
    folder = {1:"captex7", 2:"captex8", 3:"captex7", 4:"captex8", 5:"captex8expand", 7:"captex8expand"}
    root = ROOT/folder[release]/f"release{release}"
    frames = []
    for arm in ARMS:
        frame = pd.read_csv(root/arm/"paired.csv").sort_values(KEY).reset_index(drop=True)
        if frame.duplicated(KEY).any() or not frame.hours.isin([3,6]).all():
            raise ValueError("Invalid paired windows")
        if frames:
            pd.testing.assert_frame_equal(frame[KEY+["measured_pg_m3"]],
                frames[0][KEY+["measured_pg_m3"]],check_exact=True)
        frames.append(frame)
    data = frames[0][KEY+["measured_pg_m3"]].rename(columns={"measured_pg_m3":"observed"})
    for arm,frame in zip(ARMS,frames):
        data[arm] = frame.model_pg_m3
    values = data[["observed"]+ARMS].to_numpy()
    if not np.isfinite(values).all() or (values<0).any():
        raise ValueError("Invalid concentration")
    data["start_utc"]=pd.to_datetime(data.start_utc,utc=True)
    data["release"]=release
    return data


def timing(g):
    g = g.sort_values("start_utc").reset_index(drop=True)
    h = g.hours.iloc[0]
    if g.hours.nunique()!=1 or (g.start_utc.diff().dropna()<pd.Timedelta(hours=int(h))).any():
        raise ValueError("Incompatible sampling windows")
    out = dict(windows=len(g),hours=h)
    for k in ["observed"]+ARMS:
        maximum = float(g[k].max())
        out[k+"_peak"] = maximum
        out[k+"_ties"] = int((g[k]==maximum).sum())
        out[k+"_time"] = g.start_utc.iloc[g[k].argmax()] if maximum>0 else pd.NaT
    out["eligible"] = len(g)>=2 and out["observed_peak"]>0
    out["common"] = out["eligible"] and all(out[k+"_peak"]>0 for k in ARMS)
    for k in ARMS:
        out[k+"_error"] = abs(out[k+"_peak"]-out["observed_peak"])
        out[k+"_time_error"] = (abs((out[k+"_time"]-out["observed_time"]).total_seconds())/3600
                                if out["common"] else np.nan)
    return out


def calculate(*, all_releases=False):
    detail,summary = [],[]
    releases = (1, 2, 3, 4, 5, 7) if all_releases else (1, 2, 3, 4)
    windows = pd.concat([pairs(i) for i in releases],ignore_index=True)
    for event, frame in windows.groupby("release"):
        scores = pd.DataFrame([dict(release=event,station=station,**timing(g))
                               for station,g in frame.groupby("station")])
        detail.append(scores)
        e = scores[scores.eligible]
        for arm in ARMS:
            residual = frame[arm]-frame.observed
            summary.append(dict(release=event,arm=arm,windows=len(frame),stations=len(scores),
                 rmse=np.sqrt((residual**2).mean()),mae=abs(residual).mean(),
                 eligible=len(e),missed=int((e[arm+"_peak"]==0).sum()),common=int(e.common.sum()),
                 peak_mae=e[arm+"_error"].mean(),peak_time_mae_hours=e[arm+"_time_error"].mean()))
    return pd.concat(detail,ignore_index=True),pd.DataFrame(summary),windows


def figure(data, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    fig, axes = plt.subplots(1,3,figsize=(13.4,4.5),gridspec_kw={"width_ratios":[1.2,1,1]})
    fig.subplots_adjust(left=.078,right=.98,bottom=.205,top=.76,wspace=.34)
    fig.text(.078,.92,"CAPTEX   /   Concentration errors and paired receptor windows",fontsize=16,
             color="#103944",weight="bold")
    g=data.copy()
    g["diff"]=abs(g.reviewed-g.observed)-abs(g.grid-g.observed)
    g["fixed"]=abs(g.reviewed-g.observed)-abs(g.blend-g.observed)
    for col,color,label in [("diff",COLORS[0],"vs grid"),("fixed",COLORS[1],"vs equal weights")]:
        x=np.sort(g[col].to_numpy())
        axes[0].step(x,np.arange(1,len(x)+1)/len(x),where="post",label=label,c=color)
    axes[0].axvline(0,ls="--",c="#71868b",lw=.8)
    axes[0].set_xscale("symlog",linthresh=1)
    axes[0].set(xlabel="Change in absolute error (pg/m³)",ylabel="Cumulative fraction")
    axes[0].legend(loc="lower right",frameon=False,fontsize=8)
    axes[0].set_title("All paired windows  /  n = "+str(len(g)),loc="left",fontsize=11)
    groups=g.groupby(["release","station"])
    examples=groups["diff"].mean()[(groups.size()>=3)&(groups["observed"].max()>0)]
    for ax,sign,title in zip(axes[1:],[-1,1],["Lower MAE","Higher MAE"]):
        q=examples[examples*sign>0]
        if q.empty:
            ax.axis("off")
            continue
        key=(q-q.median()).abs().idxmin()
        frame=groups.get_group(key).sort_values("start_utc")
        for field,color,label in zip(["observed"]+ARMS,["#142e35"]+COLORS,["Measured"]+LABELS):
            for r,row in enumerate(frame.itertuples()):
                ax.plot([row.start_utc,row.start_utc+pd.Timedelta(hours=row.hours)],
                        [getattr(row,field)]*2,color=color,label=label if r==0 else None,
                        lw=1.6,linestyle="--" if field=="grid" else "-")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %Hh"))
        ax.xaxis.set_major_locator(mdates.HourLocator(interval=6))
        ax.set_title(f"{title}  /  release {key[0]}, site {key[1]}",loc="left",fontsize=11)
        ax.set_xlabel(frame.start_utc.min().strftime("%b %Y")+"  ·  day and hour UTC")
        ax.set_ylabel("Concentration (pg/m³)")
        ax.tick_params(axis="x",labelsize=8)
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.18)
    axes[2].legend(loc="best",frameon=False,fontsize=8)
    fig.text(.078,.035,"Each line segment spans a measured 3 h or 6 h window. Empty intervals were not imputed.",
             fontsize=9,color="#425965")
    fig.savefig(output,dpi=210)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest",type=Path)
    parser.add_argument("--all-releases",action="store_true")
    args=parser.parse_args()
    dest=args.dest
    dest.mkdir(parents=True,exist_ok=True)
    detail,summary,data=calculate(all_releases=args.all_releases)
    for name,frame in [("timing",detail),("events",summary)]:
        frame.to_csv(dest/(name+".csv"),index=False,lineterminator="\n")
    figure(data,dest/"paired.png")
    print(summary.round(3).to_string(index=False))
