"""Compare completed NAM pilots without counting individual days as basins."""

from pathlib import Path
import argparse

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from swat_plot import _save, plot_deltas, ARMS, INK, MUTED, GREEN
from swat_weather import COHORTS


LABELS = {
    "upstream_auxiliary_amount": "上游有当日辅助雨量",
    "upstream_without_direct_amount": "上游仅历史订正",
    "outside_gauge_network": "改变在测站上游范围外",
    "unchanged": "保留原降水",
}
PALETTE = {
    "better": ("#daf2e9", GREEN, "降低"),
    "worse": ("#ffebdd", "#a74518", "升高"),
    "tie": ("#edf1f4", "#52657a", "持平"),
    "no_observations": ("#f7f8fa", "#8996a3", "无合格观测"),
}


def collect(pilots, cohorts=None):
    cohorts = COHORTS if cohorts is None else cohorts
    frames, ratios = [], []
    for region, folder in pilots.items():
        cohort = cohorts[region]
        def read(file):
            df = pd.read_csv(folder/file, dtype={"huc":str,"site":str})
            if set(df.huc) != set(cohort) or not df.site.eq(df.huc.map({h:v[0] for h,v in cohort.items()})).all():
                raise ValueError("Unexpected pilot or gauge")
            return df
        monthly, exposure = read("months.csv"), read("exposure.csv")
        if exposure.huc.duplicated().any() or monthly.duplicated(["huc","month"]).any():
            raise ValueError("Duplicate basin or month")
        if not monthly.groupby("huc").month.apply(lambda x: sorted(x) == list(range(1,13))).all():
            raise ValueError("Incomplete calendar")
        metrics = read("metrics.csv")
        scores = metrics.pivot(index="huc",columns="arm",values="rmse")
        if set(scores.columns) != set(ARMS):
            raise ValueError("Expected five controls including delivery")
        if not np.isfinite(scores.to_numpy()).all():
            raise ValueError("Nonfinite metric")
        for huc in cohort:
            t = monthly.loc[monthly.huc.eq(huc)]
            n = t.eligible.sum()
            if not metrics.loc[metrics.huc.eq(huc), "n"].eq(n).all():
                raise ValueError("Different observations across controls")
            if not n or n != exposure.loc[exposure.huc.eq(huc), "eligible"].item():
                raise ValueError("Different evaluation samples")
            v = scores.loc[huc]
            np.testing.assert_allclose(t.sse_change.sum()/n, v.delivered**2-v.single**2, atol=1e-6,rtol=0)
            for key in ("single","fixed","uniform","candidate"):
                delta = v.delivered - v[key]
                ratios.append(dict(region=region, huc=huc, site=cohort[huc][0], control=key,
                                  outcome="tie" if abs(delta)<1e-9 else "better" if delta<0 else "worse",
                                  delta_rmse=delta))
        frames.append(exposure.rename(columns={"eligible":"annual_eligible",
                                               "eligible_flow_changes":"annual_flow_changes"})
                      .assign(region=region).merge(monthly, on=["huc","site"], validate="1:m"))
    all_cases = pd.concat(frames,ignore_index=True)
    if all_cases.duplicated(["huc","month"]).any():
        raise ValueError("Basin double counted")
    return all_cases, pd.DataFrame(ratios)


def monthly_chart(table, out):
    cases = list(table.groupby("huc",sort=False))
    height = 2.8 + .77*len(cases)
    fig = Figure(figsize=(13.6, height))
    fig.text(.04,1-.47/height,"2019 年各流域的月度流量误差变化",fontsize=18,weight="bold")
    fig.text(.04,1-.83/height,"格内为交付减去单源的月 RMSE（m³/s）。下排为共同有效天数。每个测站仅代表一个河段出口。",color=MUTED)
    left, width = .255, .058
    for m in range(12):
        fig.text(left+(m+.5)*width,1-1.32/height,f"{m+1} 月",ha="center",fontsize=10,color=MUTED)
    for j,(huc,group) in enumerate(cases):
        y = 1-(1.79+j*.77)/height
        row = group.iloc[0]
        fig.text(.04,y+.02/height,f"{huc}    ·    {row.site}",fontsize=11,weight="bold")
        fig.text(.04,y-.225/height,LABELS[row.exposure],fontsize=9.4,color=MUTED)
        for rec in group.itertuples():
            x = left+(rec.month-1)*width
            bg,fg,_ = PALETTE[rec.comparison]
            fig.add_artist(Rectangle((x,y-.31/height),width-.002,.66/height,transform=fig.transFigure,
                                     facecolor=bg,linewidth=0,zorder=-1))
            d = rec.rmse_delivered-rec.rmse_single
            label = "—" if not rec.eligible else ("0" if rec.comparison=="tie" else f"{d:+.2g}")
            fig.text(x+.49*width,y+.015/height,label,ha="center",fontsize=9.3,weight="bold",color=fg)
            fig.text(x+.49*width,y-.185/height,str(rec.eligible),ha="center",fontsize=8.4,color=fg)
    for i, (bg,fg,label) in enumerate(PALETTE.values()):
        fig.text(.04+.12*i,.63/height,"  "+label+"  ",bbox=dict(fc=bg,ec="none",pad=4),color=fg,fontsize=10)
    fig.text(.04,.22/height,"月度统计只用于诊断。各月观测覆盖不同，全年 RMSE 由共同有效日的平方误差计算。",color=MUTED,fontsize=9.5)
    _save(fig, out/"monthly_comparison.svg")


def build(root):
    rows, deltas = collect({"mo":root, "mn":root/"north"})
    summary = deltas.groupby(["control","outcome"]).size().unstack(fill_value=0)
    summary.reindex(columns=["better","tie","worse"], fill_value=0).to_csv(
        root/"paired_counts.csv", lineterminator="\n")
    with mpl.rc_context({"font.family":["Microsoft YaHei","DejaVu Sans"],"text.color":INK,
                         "svg.hashsalt":"nam-paired-rmse-2019","svg.fonttype":"path"}):
        monthly_chart(rows, root)
        cases = [(huc, site, group.set_index("control").delta_rmse)
                 for (huc, site), group in deltas.groupby(["huc", "site"], sort=False)]
        plot_deltas(cases, root/"all_rmse_changes.svg")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    build(parser.parse_args().out)
