"""Plot the two preassigned station panels, with one bar per distinct experiment."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .pm25_audit import HERE, load
    from .pm25_routes import verify
else:
    from pm25_audit import HERE, load
    from pm25_routes import verify

PLANS = [
    ("auto", "neither", "Neither action"),
    ("auto", "replacement", "Replacement only"),
    ("auto", "rollback", "Rollback only"),
    ("auto", "combined", "Both actions"),
    ("tree", "combined", "Tree, both actions"),
    ("auto", "balanced", "Stratified, 24 days"),
    ("auto", "random", "Random, 24 days"),
]


def metrics(path=HERE):
    routes = pd.read_csv(path/"routes.csv")
    ref = load(path/"post-root.csv")
    verify(routes, ref)
    rows = []
    for years in ((2024, 2025), (2022, 2023)):
        for mode, arm, label in PLANS:
            g = routes[(routes.year.isin(years)) & (routes["mode"] == mode) & (routes.arm == arm)]
            days = int(g.days.sum())
            if days != 1920 or len(g[["year","site"]].drop_duplicates()) != 32:
                raise ValueError("Missing station-days")
            site = g.groupby(["year", "site"])
            base = np.sqrt(g.base_sse.sum()/days)
            delta = np.sqrt(g.candidate_sse.sum()/days) - base
            release = g.candidate_sse.where(g.released, g.base_sse)
            rows.append(dict(years=f"{years[0]}-{years[1]}", mode=mode, arm=arm, label=label,
                             days=days, candidate_delta=delta, severe=int(g.severe.sum()),
                             released=int(site.released.first().sum()),
                             delivery_delta=np.sqrt(release.sum()/days)-base,
                             delivery_severe=int(g.severe[g.released].sum())))
    return pd.DataFrame(rows)


def plot(data, dest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, teal, rust = "#17334a", "#4d6375", "#087868", "#ae491b"
    fig = plt.figure(figsize=(12, 6.8), facecolor="white")
    fig.text(.045, .925, "PM2.5    /    Candidate performance before delivery review",
             color=ink, fontsize=18, weight="bold")
    fig.text(.045, .87, "Two disjoint sets of 32 stations. Within each set, all methods use the same 60 held-out days per station.",
             fontsize=11, color=muted)
    for idx, year in enumerate(("2024-2025", "2022-2023")):
        rows = data[data.years == year]
        x0 = .211 + idx*.404
        fig.text(x0, .791, ("Diagnostic stations" if idx == 0 else "New stations") + "   " + year,
                 fontsize=13, color=ink, weight="bold")
        left = fig.add_axes([x0, .242, .219, .469])
        right = fig.add_axes([x0+.254, .242, .118, .469])
        y = np.array([0, 1, 2, 3, 4, 5.38, 6.38])
        for a in (left, right):
            a.set_ylim(6.94, -.56)
            a.set_yticks([])
            a.spines[:].set_visible(False)
            a.xaxis.grid(True, color="#dbe5eb", lw=.65)
            a.set_axisbelow(True)
            a.tick_params(axis="x", labelsize=9, colors=muted, length=0, pad=6)
            a.axhline(4.7, color="#cad5db", lw=.9)
        left.set_xlim(-.088, .063)
        left.set_xticks([-.06, -.03, 0, .03])
        left.axvline(0, color=ink, lw=1)
        left.set_title("RMSE change (µg/m³)", fontsize=10.5, color=muted, loc="left", pad=9)
        right.set_xlim(0, 34)
        right.set_xticks([0, 10, 20, 30])
        right.set_title("Severe days", fontsize=10.5, color=muted, loc="left", pad=9)
        if idx == 0:
            left.set_yticks(y, rows.label, fontsize=10, color=ink)
            left.tick_params(axis="y", length=0, pad=10)
        for pos, row in zip(y, rows.itertuples(), strict=True):
            delta = row.candidate_delta
            left.barh(pos, delta, height=.43, color=teal if delta < 0 else rust)
            left.text(delta+(.002 if delta > 0 else -.002), pos, f"{delta:+.3f}",
                      ha="left" if delta > 0 else "right", va="center", color=ink, fontsize=8.5)
            right.barh(pos, row.severe, height=.43, color="#c97940")
            right.text(row.severe+1, pos, str(row.severe), va="center", fontsize=9, color=ink)
    fig.text(.045, .13, "Negative change = lower RMSE than the nearest station. Severe days count adverse station-days under the original rule.",
             color=muted, fontsize=10)
    fig.text(.045, .071, "Delivery review retained the baseline at all 32 new stations in all seven comparisons.",
             color=ink, weight="bold", fontsize=11)
    with dest.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=210)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    plot(metrics(), parser.parse_args().dest)
