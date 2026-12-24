"""Draw the 2019 SWAT+ hydrographs and one paired error difference per basin.

Only consumes the scored CSVs. Never reruns, reselects or imputes a scenario.
"""
import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.dates as mdates
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

ARMS = ("single", "fixed", "uniform", "candidate", "delivered")
INK, MUTED, GREEN = "#142c36", "#466072", "#007469"
STYLE = {
    "observed": ("USGS 实测", INK, 1.4, "-"),
    "single": ("原始单源", "#517ba6", 1.1, "-"),
    "fixed": ("固定方法", "#bb5621", 1.1, "-"),
    "uniform": ("统一方案", "#8062aa", 1.0, "--"),
    "candidate": ("复核前候选", "#b38a30", 1.0, ":"),
    "delivered": ("平台交付", GREEN, 1.6, "-"),
}


def load_cases(work, out):
    summary = pd.read_csv(out / "metrics.csv", dtype={"huc": str, "site": str, "arm": str})
    if summary.empty or not summary.huc.str.fullmatch(r"[0-9]{8}").all():
        raise ValueError("Expected HUC8 identifiers")
    if summary.site.isna().any() or summary.huc.isna().any():
        raise ValueError("Missing basin or gauge")
    cases = []
    dates = pd.date_range("2019-01-01", "2019-12-31")
    for huc, metrics in summary.groupby("huc"):
        if (set(metrics.arm) != set(ARMS) or metrics.arm.duplicated().any()
                or metrics.site.nunique() != 1):
            raise ValueError(f"{huc}: require a single gauge and five unique methods")
        table = pd.read_csv(work / "swat" / huc / "pairs.csv", parse_dates=["date"]).set_index("date")
        if not table.index.equals(dates) or not table.eligible.isin([0, 1]).all():
            raise ValueError(f"{huc}: incomplete calendar or ambiguous eligibility")
        values = table[list(STYLE)].where(table.eligible.eq(1), axis=0).astype(float)
        paired = values.loc[table.eligible.eq(1)]
        if (paired.empty or not np.isfinite(paired).all().all()
                or not metrics.n.eq(len(paired)).all()):
            raise ValueError(f"{huc}: inconsistent evaluation sample")
        errors = paired[list(ARMS)].sub(paired.observed, axis=0)
        rmse = (errors ** 2).mean() ** 0.5
        reported = metrics.set_index("arm").loc[list(ARMS), "rmse"]
        if not np.allclose(rmse, reported, rtol=1e-6, atol=5.1e-7):
            raise ValueError(f"{huc}: metrics disagree with daily pairs")
        cases.append((huc, metrics.site.iloc[0], values, rmse))
    return cases


def _style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, colors=MUTED)
    ax.set_axisbelow(True)


def _save(fig, path):
    fig.savefig(path, metadata={"Date": None}, format="svg")
    # Normalize the SVG writer's whitespace for deterministic, diffable files.
    lines = path.read_text(encoding="utf8").splitlines()
    path.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf8", newline="\n")


def hydrographs(cases, out):
    height = 2.1 + 2.45 * len(cases)
    fig = Figure(figsize=(12.4, height))
    fig.text(.052, 1-.45/height, "SWAT+  水文模拟与出口实测", weight="bold", fontsize=18)
    fig.text(.947, 1-.45/height, "2019 年    /    日流量   (m³/s)", ha="right", color=MUTED)
    axes = fig.subplots(len(cases), 1, squeeze=False)[:, 0]
    fig.subplots_adjust(left=.09, right=.95, top=1-1.64/height, bottom=.85/height, hspace=.56)
    for ax, (huc, site, data, rmse) in zip(axes, cases):
        _style(ax)
        ax.grid(axis="y", color="#dbe5e9", lw=.8)
        ax.set_xlim(data.index.min(), data.index.max())
        ax.set_ylim(bottom=min(0, data.min().min()), top=1.05 * max(1, data.max().max()))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m"))
        for arm, (label, color, width, linestyle) in STYLE.items():
            ax.plot(data.index, data[arm], color=color, lw=width, ls=linestyle,
                    label=label, zorder=4 if arm == "observed" else 3)
        ax.set_title(f"HUC {huc}    ·    USGS {site}", loc="left", pad=10, fontsize=11, weight="bold")
        same = data.delivered.equals(data.single)
        note = "交付与单源流量重合    ·    " if same else ""
        n = int(data.observed.count())
        ax.set_title(f"{note}{n} 个有效日    ·    交付 RMSE  {rmse.delivered:.3f} m³/s",
                     loc="right", pad=10, color=MUTED, fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper left",
               bbox_to_anchor=(.045, 1-.61/height), ncol=len(STYLE), columnspacing=1.8)
    fig.text(.052, .24/height, "横轴为月份。仅绘制共同评价日，缺口保留。各流域采用独立纵轴，同一流域内各方案共用刻度，数值相同时曲线重合。",
             color=MUTED, fontsize=9.5)
    _save(fig, out / "hydrographs.svg")


def changes(cases, out):
    deltas = [(huc, site, {"single": r.delivered - r.single, "fixed": r.delivered - r.fixed})
              for huc, site, _, r in cases]
    plot_deltas(deltas, out / "rmse_changes.svg")


def plot_deltas(cases, destination):
    height = 2.55 + .86 * len(cases)
    fig = Figure(figsize=(12.4, height))
    fig.text(.052, 1-.45/height, "平台交付相对两种对照的流量误差变化", fontsize=17, weight="bold")
    fig.text(.052, 1-.80/height, "每个流域各有两个观测对比点。横轴为交付 RMSE 减去对应对照 RMSE，负值表示改善。", color=MUTED)
    ax = fig.subplots()
    fig.subplots_adjust(left=.225, right=.88, top=1-1.56/height, bottom=.98/height)
    _style(ax)
    ax.grid(axis="x", color="#dbe5e9", lw=.8)
    ax.axvline(0, color=INK, lw=.9)
    ax.set_ylim(len(cases)-.5, -.5)
    ax.set_yticks(range(len(cases)), [f"HUC {huc}\nUSGS {site}" for huc, site, *_ in cases])
    ax.tick_params(axis="y", pad=18)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.set_xlabel("ΔRMSE  (m³/s)", labelpad=6)
    extent = 0.
    for control, marker, offset in (("single", "o", -.13), ("fixed", "D", .13)):
        name, color, *_ = STYLE[control]
        dx = [r[control] for _, _, r in cases]
        extent = max(extent, max(map(abs, dx)))
        yy = np.arange(len(cases)) + offset
        ax.hlines(yy, 0., dx, color=color, lw=1.5)
        ax.scatter(dx, yy, color=color, marker=marker, edgecolors="white", lw=.8,
                   s=64, zorder=3, label=f"相对{name}")
        for y, value in zip(yy, dx):
            ax.text(1.025, y, "0" if value == 0 else f"{value:+.4g}", va="center",
                    transform=ax.get_yaxis_transform(), color=color, weight="bold")
    ax.set_xlim(-1.12 * (extent or 1.), 1.12 * (extent or 1.))
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", frameon=False,
               bbox_to_anchor=(.045, 1-.94/height), ncol=2)
    fig.text(.052, .19/height, "零差可能源于回退，也可能是误差相同。是否使用了融合输入应以实际写入记录为准。每个流域只计一个案例。",
             color=MUTED, fontsize=9.5)
    _save(fig, destination)


def render(work, out):
    cases = load_cases(work, out)
    with mpl.rc_context({"font.family": ["Microsoft YaHei", "DejaVu Sans"],
                         "text.color": INK, "axes.titlecolor": INK, "axes.labelcolor": MUTED,
                         "svg.hashsalt": "swat-2019-flow", "svg.fonttype": "path"}):
        hydrographs(cases, out)
        changes(cases, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    render(args.work, args.out)
