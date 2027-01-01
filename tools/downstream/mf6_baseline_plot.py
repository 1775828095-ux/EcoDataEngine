"""Show original model and version reproducibility, separately from well availability."""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .mf6_usgs_baseline import MODEL, read_head, compare
else:
    from mf6_usgs_baseline import MODEL, read_head, compare


def main(data, work, image):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    case = work/"case"
    domain = np.loadtxt(case/(MODEL+".idomain"), dtype=np.int32)
    ref = read_head(work/"usgs.hds")
    output = read_head(case/(MODEL+".hds"))
    check = compare(ref, output, domain)
    report = json.loads((work/"audit.json").read_bytes())
    if check != report["against_published_simulation"]:
        raise ValueError("Run and published comparison differ")
    selected = domain==1
    with np.load(data/"gl_screen.npz") as f:
        aux = np.where(selected, f["common"].astype(float), np.nan)
    wells = json.loads((data/"wells.json").read_bytes())["unconfined_inventory"]
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":"#162d42",
                         "axes.titleweight":"bold","axes.titlecolor":"#162d42"})
    fig, axes = plt.subplots(3,1,figsize=(8.4,15), layout="constrained")
    fig.suptitle("Tennessee basin   /   MODFLOW 6 steady-state baseline", fontsize=15, weight="bold")
    for ax in axes:
        ax.set_axis_off()
    axes[0].set_title("A    Reproduced hydraulic head", loc="left")
    extent = (0, domain.shape[1]*.25, 0, domain.shape[0]*.25)
    style = dict(extent=extent, interpolation="nearest")
    head = axes[0].imshow(np.where(selected, output, np.nan), cmap="viridis", **style)
    fig.colorbar(head, ax=axes[0], shrink=.72, label="Elevation (m)")
    axes[1].set_title("B    Absolute difference from the published simulation", loc="left")
    delta = np.abs(output[selected]-ref[selected])*1000
    limit = float(delta.max())
    # Downsample with max pooling so a single large difference cannot disappear.
    field = np.zeros_like(output)
    field[selected] = delta
    padded = np.pad(field, ((0,3),(0,0)))
    shown = padded.reshape(-1,4,field.shape[1]//4,4).max(axis=(1,3))
    visible = np.pad(selected, ((0,3),(0,0))).reshape(-1,4,field.shape[1]//4,4).any(axis=(1,3))
    diff = axes[1].imshow(np.where(visible,shown,np.nan), cmap="magma", vmin=0, vmax=limit,
                          extent=(0,extent[1],-.75,extent[3]), interpolation="nearest")
    fig.colorbar(diff, ax=axes[1], shrink=.72, label="Max per 1 km block (mm)")
    axes[2].set_title("C    Auxiliary map screen and provisional wells", loc="left")
    axes[2].imshow(aux, cmap=ListedColormap(["#d7dfe5","#197d73"]), **style)
    from matplotlib.patches import Patch
    dots = axes[2].scatter([(r["col0"]+.5)*.25 for r in wells],
                           [extent[3]-(r["row0"]+.5)*.25 for r in wells],
                           color="#c95219", s=54, edgecolor="white", label="Provisional wells")
    axes[2].legend(handles=[Patch(color="#197d73",label="Unique coverage"),
                           Patch(color="#d7dfe5",label="Excluded"),dots], frameon=False,
                   loc="upper center",bbox_to_anchor=(.5,0), ncol=3)
    fig.savefig(image, dpi=215)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "work", "image"):
        parser.add_argument(name,type=Path)
    main(**vars(parser.parse_args()))
