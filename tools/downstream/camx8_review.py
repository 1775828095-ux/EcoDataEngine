"""Post hoc paired diagnostics for the unchanged 11-hour CAMx 7.40 holdout."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

if __package__:
    from . import camx_round3 as prior
else:
    import camx_round3 as prior


CELL = ["row_0", "col_0"]
TESTS = ("default", "trial", "full")
CONTROLS = ("original", "fixed")


def compare(pairs):
    """Pool squared errors within cells. Never average observations before scoring."""
    if not pairs.default_ppb.equals(pairs.original_ppb):
        raise ValueError("Published default must be the original")
    keys = ["site", *CELL]
    sq = pairs[keys].copy()
    for arm in prior.ARMS:
        sq[arm] = (pairs[arm + "_ppb"] - pairs.observed_ppb)**2
    if not np.isfinite(sq[list(prior.ARMS)]).all().all():
        raise ValueError("Missing or invalid values")
    cells = sq.groupby(CELL, sort=True)
    counts = cells.site.nunique().rename("sites")
    sites = sq.groupby(keys, sort=True)[list(prior.ARMS)].mean().join(counts)
    grids = cells[list(prior.ARMS)].mean().join(counts)
    output, summaries = {}, []
    for name, mse in (("sites", sites), ("grids", grids)):
        metrics = np.sqrt(mse[list(prior.ARMS)])
        series = metrics.rename(columns=lambda k: k + "_rmse_ppb").join(mse.sites)
        overall = np.sqrt(mse[list(prior.ARMS)].mean())
        for arm in TESTS:
            for control in CONTROLS:
                delta = metrics[arm] - metrics[control]
                series[arm + "_minus_" + control] = delta
                status = prior.outcome(delta)
                summaries.append(dict(unit=name, total=len(delta), arm=arm, control=control,
                                      improved=int(sum(status == "improved")), tied=int(sum(status == "tied")),
                                      worse=int(sum(status == "worse")), min_ppb=delta.min(),
                                      median_ppb=delta.median(), max_ppb=delta.max(),
                                      rmse_ppb=overall[arm], control_ppb=overall[control],
                                      overall_delta_ppb=overall[arm]-overall[control]))
        output[name] = series.reset_index()
    output["summary"] = pd.DataFrame(summaries)
    return output


def locked_panel():
    panel = prior.load_panel()
    tables = compare(panel)
    if len(tables["grids"]) != 127 or tables["grids"].sites.sum() != 162:
        raise ValueError("Study coverage changed")
    previous = pd.read_csv(prior.WINDOW/"metrics.csv").set_index("arm")
    for r in tables["summary"].query('unit == "sites"').itertuples():
        np.testing.assert_allclose([r.rmse_ppb, r.overall_delta_ppb], [
            previous.at[r.arm,"rmse_ppb"], previous.at[r.arm,"rmse_minus_"+r.control]],
            rtol=0, atol=prior.TOL)
    return panel, tables


def draw(panel, tables, path):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import fontManager
    fonts = {f.name for f in fontManager.ttflist}
    preferred = ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DengXian"]
    font = next((k for k in preferred if k in fonts), None)
    if not font:
        raise ValueError("A CJK font is required")
    ink, teal, rust, grey = "#17334C", "#007D76", "#B74624", "#4B6472"
    mpl.rcParams.update({"font.family":["DejaVu Sans",font], "font.size":10,
                         "text.color":ink, "axes.labelcolor":ink, "xtick.color":grey,
                         "ytick.color":grey,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.spines.left":False,"axes.spines.bottom":False})
    sites = tables["sites"]
    fig = plt.figure(figsize=(14,9.3), facecolor="white")
    fig.text(.043,.936,"CAMx   /   臭氧初始场订正与实际交付",size=20,weight="bold")
    fig.text(.043,.889,"2016 年 6 月 10 日    ·    02–13 UTC    ·    162 个完整留站分布于 127 个主网格    ·    共 1,782 个站时",size=11)
    for c,(base,bname) in enumerate([("original","原场"), ("fixed","固定各半")]):
        for r,(arm,label) in enumerate([("default","默认交付"),("trial","试用方案")]):
            left, y = .076+c*.48, .665-r*.215
            ax = fig.add_axes([left,y,.385,.13])
            delta = np.sort(sites[f"{arm}_minus_{base}"].to_numpy())
            counts = prior.outcome(delta)
            title = f"{label} 减 {bname}    /    改善 {sum(counts=='improved')}    持平 {sum(counts=='tied')}    退化 {sum(counts=='worse')}"
            ax.set_title(title,loc="left",fontsize=11,pad=9,weight="bold")
            ax.axhline(0,color=ink,lw=.75)
            ax.bar(np.arange(len(delta)),delta, width=1, color=np.where(delta<0,teal,rust))
            if not np.any(delta):
                ax.text(.5,.70,"默认交付保留原场，全部站时逐值相同",ha="center",transform=ax.transAxes,fontsize=10)
            ax.set_xlim(-.5,len(delta)-.5)
            ax.set_xticks([])
            ax.set_ylabel("ΔRMSE  (ppb)")
            ax.tick_params(length=0,pad=5,labelsize=9)
            ax.grid(axis="y",lw=.5,color="#DCE6EA")
            ax.set_axisbelow(True)
    fig.text(.076,.410,"每幅图按站点差值独立升序排列，纵轴范围不同。绿色为改善，橙色为退化。下图按默认交付相对固定各半的差值选取两端站点。",fontsize=10,color=grey)
    order = sites.sort_values(["default_minus_fixed","site"])
    for c,(pos,label) in enumerate([(0,"改善最多"),(-1,"退化最多")]):
        row = order.iloc[pos]
        sub = panel[panel.site.eq(row.site)]
        ax = fig.add_axes([.076+c*.48,.135,.385,.18])
        ax.set_title(f"{label}    /    {row.site}    ·    ΔRMSE  {row.default_minus_fixed:+.3f} ppb",loc="left",pad=10,fontsize=11,weight="bold")
        for key,color,ls,name in [("default",ink,"-","原场（默认交付）"),("fixed","#AD710A","--","固定各半"),
                                  ("trial",teal,"-","试用方案"),("full","#835AA9",":","全量订正"),
                                  ("observed",rust,"-","AQS 实测")]:
            ax.plot(sub.hour_utc,sub[key+"_ppb"],ls=ls,color=color,label=name,
                    marker="o" if key=="observed" else None,ms=4,lw=1.6)
        ax.set_xticks(prior.HOURS,[f"{h:02d}" for h in prior.HOURS])
        ax.set_ylabel("臭氧  (ppb)")
        ax.set_xlabel("小时平均值起点  (UTC)")
        ax.tick_params(length=0,pad=4,labelsize=9)
        ax.grid(axis="y",lw=.5,color="#DCE6EA")
        ax.set_axisbelow(True)
    fig.legend(*ax.get_legend_handles_labels(),ncol=5,frameon=False,loc="lower center",bbox_to_anchor=(.5,.018))
    fig.savefig(path,dpi=235)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    out = parser.parse_args().out
    pairs,tables = locked_panel()
    out.mkdir(exist_ok=False, parents=True)
    for key,data in tables.items():
        data.to_csv(out/(key+".csv"),index=False,lineterminator="\n")
    print(tables["summary"].to_string(index=False))
    print(tables["grids"].sites.value_counts())
    print(tables["sites"].sort_values("default_minus_fixed").iloc[[0,-1]].to_string(index=False))
    draw(pairs, tables, out/"comparison.png")
