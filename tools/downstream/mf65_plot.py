"""Map response, not error, at modified cells. Only NC-144 has a scored head."""
from pathlib import Path
import csv
import json
import sys
import numpy as np


def draw(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    matplotlib.rcParams.update({"svg.hashsalt": "mf65", "svg.fonttype": "none", "font.size": 10})
    with (path/"response.csv").open(encoding="ascii") as f:
        cells = {(int(r["row0"]),int(r["col0"])):float(r["fixed_minus_single_head_m"])
                 for r in csv.DictReader(f)}
    r, c = np.array(list(cells)).T
    audit = json.loads((path/"verification.json").read_bytes())
    scores = audit["scores"]
    fig, (ax,b) = plt.subplots(ncols=2, figsize=(9, 4), layout="constrained")
    image = ax.scatter(c, r, c=list(cells.values()), marker="s", s=32, linewidths=0,
                       cmap="RdBu_r", norm=TwoSlopeNorm(0, vmin=-0.4, vmax=0.4))
    ax.plot(2226, 909, "o", ms=6, color="#172128", markeredgecolor="white")
    ax.annotate("NC-144", (2226,909), xytext=(2211,905), arrowprops={"arrowstyle":"->"})
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set(xlabel="Column (0-based)", ylabel="Row (0-based)", title="A    Fixed minus single head")
    fig.colorbar(image, ax=ax, shrink=0.72, label="Simulated difference (m)")
    order = ("single","fixed","platform")
    for row, mode in enumerate(order):
        h = scores[mode]["steady_head_m"]
        h0 = audit["observed_head_m"]
        b.plot([h,h0], [row,row], color="#c7d3da", lw=3)
        b.plot(h, row, "o", color="#1d5887" if mode=="fixed" else "#177260")
        b.annotate(f"{h:.3f}", (h,row), xytext=(7,6), textcoords="offset points")
    b.axvline(h0, color="#273842", ls="--", lw=1)
    b.set(ylabel="", xlabel="Head (m NAVD88)", ylim=(2.55,-.7), xlim=(644.1,645.35),
          yticks=[0,1,2], yticklabels=["Single","Fixed","Platform"], title="B    One well, one steady head")
    b.text(h0-.02, -.42, f"NC-144 observed  {h0:.3f}", ha="right")
    for a in [ax,b]:
        a.spines[["right","top"]].set_visible(False)
    fig.savefig(path/"response.svg", metadata={"Date": None})
    plt.close(fig)
    svg = path / "response.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf8").splitlines())
                   + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    draw(Path(sys.argv[1]))
