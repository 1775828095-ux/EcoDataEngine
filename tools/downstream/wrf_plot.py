"""Plot only the preregistered legacy-pass stratum of archive diagnostics."""
import argparse
import csv
from datetime import datetime
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


def plot(source, destination):
    with source.open(encoding="utf8") as stream:
        data = [r for r in csv.DictReader(stream) if r["qc"] == "passed"]
    mpl.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "wrf-archive-v1",
                         "font.family": "DejaVu Sans", "font.size": 10, "text.color": "#142c36",
                         "axes.labelcolor": "#274253", "xtick.color": "#466072", "ytick.color": "#466072"})
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.6), sharex="col")
    fig.subplots_adjust(left=.095, right=.965, bottom=.19, top=.79, wspace=.21, hspace=.23)
    for col, case in enumerate(("W00", "W23")):
        rows = [r for r in data if r["case"] == case]
        timeline = sorted({r["wrf_utc"] for r in rows})
        if not timeline:
            raise ValueError(f"No paired archive rows for {case}")
        stamps = [datetime.fromisoformat(stamp) for stamp in timeline]
        axes[0, col].set_title(f"{case}   ·   {stamps[0].strftime('%d %b %Y')}   ·   {len(rows)} pairs",
                               loc="left", pad=10, fontsize=11, fontweight="bold")
        for i, (key, label) in enumerate([("C", "Air temperature (°C)"), ("m_s", "Wind speed (m/s)")]):
            ax = axes[i, col]
            for method, title, color, marker in [("obs", "NOAA station mean", "#08756a", "o"),
                                                  ("wrf", "Archived WRF mean", "#b05023", "s")]:
                values = [np.mean([float(r[f"{method}_{key}"]) for r in rows if r["wrf_utc"] == stamp])
                          for stamp in timeline]
                ax.plot(range(len(timeline)), values, marker=marker, lw=2, ms=5, color=color, label=title)
            ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dbe5e9", lw=.85)
            ax.tick_params(length=0, pad=6)
            ax.set_ylabel(label, labelpad=8)
            ax.set_xticks(range(len(timeline)), [stamp.strftime("%H") for stamp in stamps])
        axes[1, col].set_xlabel("Valid hour (UTC)", labelpad=5)
    fig.text(.055, .93, "WRF archive and coastal station observations", fontsize=17, fontweight="bold")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.045, .91),
               ncol=2, frameon=False)
    fig.text(.055, .052, "Same matched stations at each time in both series. Legacy QC pass codes 1 and 5 only.",
             color="#466072")
    fig.text(.055, .022, "Archived runs only. No SST treatment comparison or native rerun.", color="#466072")
    fig.savefig(destination, metadata={"Date": None} if destination.suffix == ".svg" else {}, dpi=180)
    plt.close(fig)
    if destination.suffix == ".svg":
        lines = destination.read_text(encoding="utf8").splitlines()
        destination.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    plot(args.pairs, args.destination)
