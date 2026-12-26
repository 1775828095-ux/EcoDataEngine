"""Draw an hourly ozone response panel from only the matched, released station rows."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .camx_window import summarize
else:
    from camx_window import summarize

LINES = {"observed": ("AQS observed", "#1B2738", "-"),
         "original": ("Original = default", "#486C9A", "-"),
         "fixed": ("Fixed 50:50", "#C69423", "--"),
         "full": ("Full correction", "#BB5438", "-."),
         "trial": ("Platform trial", "#008272", "-")}


def draw(folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    pairs = pd.read_csv(folder/"pairs.csv").sort_values(["site","hour_utc"])
    _, _, hourly = summarize(pairs)
    def station_rms(arm):
        return np.sqrt((pairs[arm+"_ppb"]-pairs.observed_ppb).pow(2).groupby(pairs.site).mean())
    delta = (station_rms("trial")-station_rms("original")).sort_values(kind="stable")
    fig, axs = plt.subplots(2, 2, figsize=(11.4,7.2))
    fig.subplots_adjust(left=.075, right=.97, top=.78, bottom=.12, wspace=.23, hspace=.55)
    fig.text(.075,.93,"CAMx   /   Surface ozone after the restart", fontsize=18, weight="bold", color="#172E44")
    fig.text(.075,.88,f"10 June 2016    |    36 km   •   {len(delta)} complete sites   •   "
             "11 hourly means   •   01–02 UTC excluded from evaluation", fontsize=10,color="#40596F")
    fig.legend([Line2D([], [], color=c, ls=ls, lw=2) for _,c,ls in LINES.values()],
               [v[0] for v in LINES.values()], ncol=5, frameon=False, loc="upper left",
               bbox_to_anchor=(.066,.87),fontsize=10)
    a,b = axs[0]
    a.set_title("A    Hourly RMSE across sites",loc="left",weight="bold",fontsize=12)
    a.set_ylabel("RMSE (ppb)")
    for key, (_,color,ls) in LINES.items():
        if key == "observed":
            continue
        p = hourly[hourly.arm.eq(key)]
        a.plot(p.hour_utc, p.rmse_ppb, color=color, ls=ls, lw=1.9)
    b.set_title("B    Trial minus original at each site",loc="left",weight="bold",fontsize=12)
    b.bar(np.arange(len(delta)),delta,color=np.where(delta<0,"#008272","#BB5438"),width=1)
    b.axhline(0,color="#38475A",lw=.7)
    b.set_ylabel("RMSE change (ppb)")
    b.set_xlabel(f"Sites ranked by change     /     {(delta<0).sum()} lower, {(delta>0).sum()} higher")
    b.set_xticks([])
    for ax, pos, title in zip(axs[1], [0,-1], ["C    Largest reduction","D    Largest increase"]):
        site = delta.index[pos]
        p = pairs[pairs.site.eq(site)]
        ax.set_title(f"{title}    /    {site}",loc="left",weight="bold",fontsize=12)
        ax.set_ylabel("Ozone (ppb)")
        for key, (_,color,ls) in LINES.items():
            ax.plot(p.hour_utc,p[key+"_ppb"],color=color,ls=ls,lw=1.8,
                    marker="o" if key=="observed" else None,ms=3.2)
    for ax in axs.flat:
        if ax is not b:
            ax.set_xticks(range(2,13,2))
            ax.set_xlabel("Start of averaging hour (UTC)")
        ax.spines[["top","right"]].set_visible(False)
        ax.spines[["bottom","left"]].set_color("#C4D2DB")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(axis="y",lw=.6,color="#DCE3EA")
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=9,colors="#364D62",length=0,pad=5)
    fig.text(.075,.025,"C and D show the endpoints of panel B. All comparisons use the same stations and hours.",
             fontsize=9,color="#40596F")
    fig.savefig(folder/"ozone.png", dpi=190, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    draw(**vars(parser.parse_args()))
