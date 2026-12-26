"""Post-hoc leave-one-target-out sensitivity. Does not refit or select a policy."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from summarize_air_transfer import audit


ARMS = [
    ("Fixed IDW", "combined", "idw"),
    ("Uniform candidate", "combined", "uniform"),
    ("Grouped candidate", "combined", "candidate"),
    ("Default delivery", "combined", "default_rule"),
    ("Contrast candidate", "contrast", "candidate"),
    ("Contrast delivery", "contrast", "default_rule"),
]


def paired_delta(frame, field):
    n = frame.base_n.to_numpy()
    if not (np.array_equal(n, frame[field+"_n"]) and len(n) > 1 and (n > 0).all()):
        raise ValueError("Expected matched groups with complete holdouts")
    def rmses(key):
        sse = n * frame[key+"_rmse"].to_numpy() ** 2
        if not np.isfinite(sse).all():
            raise ValueError("Every target must have finite scores")
        return np.sqrt(sse.sum()/n.sum()), np.sqrt((sse.sum()-sse)/(n.sum()-n))
    ref, ref_minus = rmses("base")
    estimate, estimate_minus = rmses(field)
    return estimate - ref, estimate_minus - ref_minus


def review(folder, year):
    audit(folder)
    data = pd.read_csv(folder/"air_transfer.csv")
    runs = json.loads((folder/"air_transfer.json").read_text(encoding="utf8"))["runs"]
    for name, arm, key in ARMS:
        g = data[(data["arm"] == arm) & (data["mode"] == "auto")].sort_values("station")
        if g["station"].duplicated().any():
            raise ValueError("Duplicate target")
        full, minus = paired_delta(g, key)
        summary = runs["auto_"+arm]
        if abs(full - (summary[key]["rmse"]-summary["base"]["rmse"])) > 1.1e-6:
            raise ValueError("Summary mismatch")
        delta = g[key+"_rmse"] - g.base_rmse
        yield dict(year=year, arm=name, targets=len(g), better=int((delta < 0).sum()),
                   tie=int((delta == 0).sum()), worse=int((delta > 0).sum()),
                   severe_days=int(g[key+"_severe"].sum()), rmse_delta=full,
                   leave_one_min=minus.min(), leave_one_max=minus.max(),
                   min_without=int(g.station.iloc[minus.argmin()]) if np.ptp(minus) else "",
                   max_without=int(g.station.iloc[minus.argmax()]) if np.ptp(minus) else "")


def plot(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": "#173647",
                         "xtick.color": "#506777", "ytick.color": "#173647",
                         "axes.spines.top": False, "axes.spines.bottom": False,
                         "axes.spines.left": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.25), sharex=True, sharey=True)
    fig.subplots_adjust(left=.19, right=.97, top=.74, bottom=.21, wspace=.13)
    fig.text(.03, .915, "PM10   /   How much does a single monitoring site matter?",
             weight="bold", size=16)
    fig.text(.03, .855, "Change in pooled RMSE relative to the nearest site (µg/m³)    ·    "
             "16 targets per year    ·    60 held-out days per target", color="#506777")
    for ax, year, color in zip(axes, (2024, 2025), ("#126d62", "#335f9c")):
        cases = [r for r in rows if r["year"] == year]
        ax.set_title(str(year), loc="left", weight="bold", color=color)
        ax.set_axisbelow(True)
        ax.grid(axis="x", lw=.7, color="#e3e9ed")
        ax.axvline(0, lw=1.2, color="#829098")
        ax.xaxis.set_major_locator(MultipleLocator(.5))
        ax.tick_params(length=0, pad=7)
        ax.set_xlim(min(r["leave_one_min"] for r in rows)-.16, max(r["leave_one_max"] for r in rows)+.15)
        ax.set_ylim(-.55,len(cases)-.45)
        ax.set_yticks(range(len(cases)), [r["arm"] for r in cases[::-1]])
        for y, case in enumerate(cases[::-1]):
            if "delivery" in case["arm"]:
                ax.axhspan(y-.45, y+.45, color="#eff5f7", zorder=-1)
            ax.plot([case["leave_one_min"], case["leave_one_max"]], [y, y],
                    color=color, lw=2, marker="|", markersize=10)
            ax.scatter(case["rmse_delta"], y, color=color, s=64, edgecolors="white", zorder=3)
    fig.text(.03, .09, "Dot = full panel     |—| = range after omitting one target at a time.    "
             "Negative values indicate lower error.", weight="bold", size=9.5)
    fig.text(.03, .04, "Shading marks delivery rules. Contrast is experimental. "
             "Ranges describe sensitivity, not confidence intervals.", color="#506777", size=9.5)
    fig.savefig(output, dpi=220, facecolor="white")
    plt.close(fig)


def main(root):
    rows = [*review(root, 2024), *review(root/"air_2025", 2025)]
    with (root/"air_stability.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    plot(rows, root/"air_stability.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder)
