"""Plot all CAMx follow-up days, then a typical improvement and deterioration."""
from pathlib import Path
import argparse

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import fontManager
import numpy as np
import pandas as pd

if __package__:
    from .camx17_transfer import CAMX, CMAQ, ADJUSTED, a
else:
    from camx17_transfer import CAMX, CMAQ, ADJUSTED, a


def examples(days):
    table = days.pivot(index=["date", "site"], columns="model", values="rmse")
    difference = (table[ADJUSTED] - table[CAMX]).dropna().sort_values(kind="stable")
    common = table.dropna()
    delta = common[ADJUSTED] - common[CAMX]
    # Closest to the median of the sign class; ties by date, then station ID.
    chosen = [(v - v.median()).abs().idxmin() for v in (delta[delta < 0], delta[delta > 0])]
    return difference, chosen


def draw(folder):
    avail = {f.name for f in fontManager.ttflist}
    font = next((n for n in ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DengXian"] if n in avail), None)
    if not font:
        raise ValueError("A Chinese text font is required")
    ink, grey, teal, orange, violet = "#15324A", "#536979", "#007C73", "#C15328", "#785CA8"
    mpl.rcParams.update({"font.family": ["DejaVu Sans", font], "font.size": 10, "text.color": ink,
                         "axes.labelcolor": ink, "xtick.color": grey, "ytick.color": grey,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#BBCAD1"})
    days = pd.read_csv(folder / "days.csv")
    pair = pd.read_csv(folder / "paired.csv", parse_dates=["utc"])
    local = pair.utc + a.OFFSET * a.HOUR
    diff, chosen = examples(days)
    fig = plt.figure(figsize=(11.8, 7.3))
    fig.text(.08, .93, "得州臭氧   /   历史订正在后续日期的表现", fontsize=18, weight="bold")
    fig.text(.08, .886, "2019 年 5、7、9 月  ·  CAMx 地表逐时结果  ·  订正方法固定后不再利用后续实测调参", color=grey)
    ax = fig.add_axes([.08, .58, .875, .208])
    ax.set_title(f"全部 {len(diff)} 个完整站日    改善 {(diff<0).sum()}    持平 {(diff==0).sum()}    退化 {(diff>0).sum()}",
                 loc="left", pad=10, color=ink, weight="bold")
    ax.bar(np.arange(1, len(diff)+1), diff, width=1, color=np.where(diff < 0, teal, orange))
    ax.axhline(0, linewidth=1, color=grey)
    ax.set(xlim=(.5, len(diff)+.5), ylabel="RMSE 变化（ppb）",
           xlabel="按站日差值从小到大排列，负值表示订正后误差降低")
    ax.grid(axis="y", color="#E1E7ED", lw=.7)
    ax.set_axisbelow(True)
    line_styles = [("observed_ppb", ink, "-", "EPA 实测"), (CAMX, grey, "--", "CAMx 原值"),
                   (ADJUSTED, teal, "-", "CAMx 历史订正"), (CMAQ, violet, ":", "CMAQ 对照")]
    axes = []
    for j, (date, site) in enumerate(chosen):
        g = pair[(pair.site == site) & (local.dt.strftime("%Y-%m-%d") == date)]
        if len(g) != 24 or g[[CMAQ, CAMX, ADJUSTED]].isna().any().any():
            raise ValueError("Incomplete representative day")
        delta = diff.loc[(date, site)]
        axis = fig.add_axes([.08+j*.47, .158, .405, .225])
        axes.append(axis)
        axis.set_title(f"{site}   ·   {date}    ΔRMSE {delta:+.2f} ppb", weight="bold",
                       loc="left", pad=10, color=orange if j else teal, fontsize=10.5)
        for field, color, style, label in line_styles:
            axis.plot(range(24), g[field], color=color, ls=style, lw=1.9, label=label)
        axis.set(xlim=(0, 23), xticks=[0, 4, 8, 12, 16, 20, 23], ylabel="臭氧（ppb）",
                 xlabel="当地标准时（UTC−6）")
        axis.grid(axis="y", color="#E1E7ED", lw=.7)
    for axis in axes:
        axis.set_ylim(0, max(a.get_ylim()[1] for a in axes))
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, frameon=False, loc="center",
               bbox_to_anchor=(.51, .46))
    fig.text(.08, .037, "下图在两种模式共有的完整站日中，分别选取最接近改善和退化组中位差值的案例。"
             "使用已发布的地表档案，未新增模式积分。", fontsize=9.5, color=grey)
    fig.savefig(folder / "transfer.png", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    draw(**vars(parser.parse_args()))
