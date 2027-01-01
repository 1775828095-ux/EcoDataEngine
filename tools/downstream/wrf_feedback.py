"""Plot W23 SST forcing and within-configuration T2 responses from raw model output."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

if __package__:
    from . import wrf_baseline as baseline
else:
    import wrf_baseline as baseline


def contrast(reference, updated):
    left, right = (baseline.read_fields(d, ("wrfinput_d01", baseline.HISTORY)) for d in (reference, updated))
    for i in (0, 2):
        baseline.wrf.check_grid(left[i], right[i])
        for name in ("LANDMASK", "LAKEMASK", "SEAICE"):
            if not np.array_equal(left[i][name], right[i][name]):
                raise ValueError("different masks")
    return (right[0]["SST"] - left[0]["SST"], right[2]["T2"] - left[2]["T2"], left[0]["LANDMASK"])


def plot(single, default, skin, skin_arms, update, out):
    source = baseline.files(single)
    alternate = baseline.files(skin)
    post = baseline.files(update, "single")
    cases = [(source, baseline.files(default, "replacement")),
             (alternate, baseline.files(skin_arms, "replacement")),
             (post, baseline.files(update, "replacement"))]
    results = []
    for (ref, changed), (vary, skin_on) in zip(cases, [(0, 0), (0, 1), (1, 0)]):
        for item in (ref, changed):
            if baseline.settings(item["namelist.output"]) != dict(SST_UPDATE=vary, SST_SKIN=skin_on):
                raise ValueError("incorrect physics")
        results.append(contrast(ref, changed))
    sst, _, mask = results[0]
    if not all(np.array_equal(a, sst) and np.array_equal(m, mask) for a, _, m in results):
        raise ValueError("different forcing support")
    if np.count_nonzero(sst) != 2186 or baseline.START.date().isoformat() != "2023-03-31":
        raise ValueError("expected the March 2023 W23 support")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": "#172d3c",
                         "svg.fonttype": "none", "svg.hashsalt": "W23-feedback"})
    fig = plt.figure(figsize=(12.6, 5.8))
    fig.text(.045, .916, "W23    /    Sea temperature and the near-surface response", fontsize=18, weight="bold")
    fig.text(.045, .855, "WRF 4.3.3    •    31 March 2023, 00 UTC    •    Replacement minus its own single-source control",
             fontsize=11, color="#476173")
    labels = ["Initial SST", "2 m air temperature", "2 m air temperature", "2 m air temperature"]
    notes = ["All configurations", "Both switches off", "sst_skin = 1", "sst_update = 1"]
    fields = [sst] + [t for _, t, _ in results]
    for index, field in enumerate(fields):
        left = [.045, .298, .522, .746][index]
        ax = fig.add_axes([left, .293, .202, .44])
        scale = 7.2 if index == 0 else 1.3
        image = ax.imshow(field, origin="lower", cmap="RdBu_r", vmin=-scale, vmax=scale, interpolation="nearest")
        ax.contour(mask, levels=[.5], colors="#23374a", linewidths=.73)
        ax.set(xticks=[], yticks=[])
        for spine in ax.spines.values():
            spine.set_color("#cbd7de")
        fig.text(left, .785, labels[index], fontsize=11, weight="bold")
        fig.text(left, .749, notes[index], fontsize=9.5, color="#476173")
        maximum = float(np.max(np.abs(field)))
        fig.text(left, .245, f"Max |change|    {maximum:.3f} K", fontsize=10, weight="bold")
        if index in (0, 2):
            start = .047 if index == 0 else .409
            width = .198 if index == 0 else .425
            cax = fig.add_axes([start, .169, width, .019])
            bar = fig.colorbar(image, cax=cax, orientation="horizontal",
                               ticks=([-7, 0, 7] if index == 0 else [-1.3, -.65, 0, .65, 1.3]))
            bar.outline.set_visible(False)
            bar.ax.tick_params(length=0, labelsize=9, pad=3, colors="#476173")
    fig.text(.045, .044, "Initial SST differs in 2,186 ocean cells. Air temperature is shown at +3 hours on one common scale. "
             "Same-day analysis, retrospective use only.", fontsize=9.5, color="#476173")
    fig.savefig(out, dpi=125, metadata={"Date": None} if out.suffix == ".svg" else {})
    plt.close(fig)
    if out.suffix == ".svg":
        lines = out.read_text(encoding="utf8").splitlines()
        out.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("single", "default", "skin", "skin_arms", "update", "out"):
        parser.add_argument(key, type=Path)
    plot(**vars(parser.parse_args()))
