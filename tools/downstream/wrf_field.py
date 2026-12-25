"""Draw the two native +3 h fields and legacy-pass station residuals in grid coordinates."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

if __package__:
    from .wrf_baseline import files, read_run
else:
    from wrf_baseline import files, read_run


def plot(run, pairs, out):
    end = read_run(files(run))[-1]
    with pairs.open(encoding="utf8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["qc"] == "passed"]
    if len(rows) != 6 or any(r["wrf_utc"] != end["time"].isoformat() for r in rows):
        raise ValueError("need the six W23 paired station rows")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": "#172d3c",
                         "svg.fonttype": "none", "svg.hashsalt": "W23-GFS-native"})
    fig, panels = plt.subplots(1, 2, figsize=(10.7, 6.6))
    fig.subplots_adjust(left=.045, right=.95, top=.80, bottom=.17, wspace=.12)
    fig.text(.065, .931, "W23   /   GFS single-source forecast", fontsize=17, weight="bold")
    fig.text(.065, .884, "WRF 4.3.3   •   31 March 2023, 03 UTC   •   +3 hours   •   30 km d01",
             color="#3f5d6e", fontsize=11)
    fields = [("C", "2 m temperature (°C)", end["T2"] - 273.15, "Spectral_r"),
              ("m_s", "10 m wind speed (m/s)", np.hypot(end["U10"], end["V10"]), "viridis")]
    for panel, (key, label, values, cmap) in zip(panels, fields):
        panel.set_title(label, loc="left", fontsize=12, weight="bold", pad=10)
        image = panel.imshow(values, origin="lower", cmap=cmap, interpolation="nearest")
        panel.contour(end["LANDMASK"], levels=[.5], colors="#202c38", linewidths=.7)
        for r in rows:
            x, y = int(r["col"]), int(r["row"])
            if not np.isclose(values[y, x], float(r["wrf_" + key])):
                raise ValueError("station and field values differ")
            bias = values[y, x] - float(r["obs_" + key])
            panel.scatter(x, y, s=26, color="white", edgecolor="#1a2732", zorder=3)
            panel.annotate(f"{bias:+.1f}", (x, y), xytext=(5, -2),
                           textcoords="offset points", fontsize=8, weight="bold",
                           bbox=dict(boxstyle="round,pad=.18", facecolor="white", edgecolor="none", alpha=.91))
        panel.set(xticks=[], yticks=[])
        panel.spines[:].set_visible(False)
        bar = fig.colorbar(image, ax=panel, shrink=.94, pad=.027, fraction=.045)
        bar.outline.set_visible(False)
        bar.ax.tick_params(length=0, pad=4, colors="#3f5d6e")
    fig.text(.065, .099, "Labels show forecast minus observation at the six matched land cells. "
             "The dark line follows the WRF land mask.", fontsize=10)
    fig.text(.065, .057, "One forecast time. The westernmost station was matched to a boundary cell. "
             "Legacy QC pass codes 1 and 5.", fontsize=9, color="#3f5d6e")
    fig.savefig(out, dpi=220, metadata={"Date": None} if out.suffix == ".svg" else {})
    plt.close(fig)
    if out.suffix == ".svg":
        lines = out.read_text(encoding="utf8").splitlines()
        out.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    plot(args.run, args.pairs, args.out)
