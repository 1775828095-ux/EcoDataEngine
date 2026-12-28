from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import xarray as xr

from ecodata.core.pipeline import P3Pipeline
from ecodata.core.schemas import EcoDataBundle
from ecodata.evaluation.p3_metrics import evaluate_downscaling

try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
except ImportError:  # available in the development QA environment
    require_matplotlib_panel_alignment = None


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "examples" / "datasets"
OUTPUT = ROOT / "output" / "p3"
METHODS = ("nearest", "bilinear", "conservative", "constrained", "peak_aware")
DISPLAY = {
    "nearest": "Nearest",
    "bilinear": "Bilinear",
    "conservative": "Conservative",
    "constrained": "Constrained QP",
    "peak_aware": "Peak-aware QP",
}


class MemoryMonitor:
    def __enter__(self):
        self.process = psutil.Process()
        self.start = self.process.memory_info().rss
        self.peak = self.start
        self.stop = threading.Event()

        def sample():
            while not self.stop.is_set():
                self.peak = max(self.peak, self.process.memory_info().rss)
                time.sleep(0.005)

        self.thread = threading.Thread(target=sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.peak = max(self.peak, self.process.memory_info().rss)

    @property
    def peak_delta_mib(self) -> float:
        return (self.peak - self.start) / 1024**2


def run_experiment() -> tuple[pd.DataFrame, dict[str, xr.Dataset]]:
    with xr.open_dataset(DATA / "p3_pm25_coarse_10km_48h.nc", engine="h5netcdf") as opened:
        coarse = opened.load()
    with xr.open_dataset(DATA / "p3_pm25_truth_2p5km_48h.nc", engine="h5netcdf") as opened:
        truth = opened.load()
    train = pd.read_csv(DATA / "p3_pm25_train_stations.csv", parse_dates=["time"])
    validation = pd.read_csv(DATA / "p3_pm25_validation_stations.csv", parse_dates=["time"])
    if set(train["station_id"]) & set(validation["station_id"]):
        raise RuntimeError("Training and validation station identifiers overlap")
    train_cells = set(zip(train.grid_y_index, train.grid_x_index))
    validation_cells = set(zip(validation.grid_y_index, validation.grid_x_index))
    if train_cells & validation_cells:
        raise RuntimeError("Training and validation grid cells overlap")

    pipeline = P3Pipeline()
    outputs: dict[str, xr.Dataset] = {}
    rows = []
    (OUTPUT / "fields").mkdir(parents=True, exist_ok=True)
    for method in METHODS:
        started = time.perf_counter()
        with MemoryMonitor() as memory:
            bundle = pipeline.run(
                EcoDataBundle(coarse.copy(deep=True)),
                method,
                tuple(truth.lat.values),
                tuple(truth.lon.values),
                train if method in {"constrained", "peak_aware"} else None,
            )
        elapsed = time.perf_counter() - started
        dataset = bundle.dataset
        dataset.attrs["experiment_training_split"] = "train only"
        dataset.attrs["validation_station_count"] = validation.station_id.nunique()
        dataset.to_netcdf(OUTPUT / "fields" / f"{method}.nc", engine="h5netcdf")
        outputs[method] = dataset
        metrics = evaluate_downscaling(dataset["value"], truth["value"], coarse["value"], validation, 4, 2.5)
        rows.append(
            {
                "method": method,
                **metrics,
                "runtime_seconds": elapsed,
                "peak_memory_delta_mib": memory.peak_delta_mib,
            }
        )
    results = pd.DataFrame(rows)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT / "comparison_metrics.csv", index=False)
    (OUTPUT / "comparison_metrics.json").write_text(
        json.dumps(results.to_dict(orient="records"), indent=2), encoding="utf-8"
    )
    return results, {"coarse": coarse, "truth": truth, **outputs}


def plot_results(results: pd.DataFrame, fields: dict[str, xr.Dataset]) -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "axes.titlesize": 7,
            "axes.labelsize": 7,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    truth = fields["truth"]["value"]
    representative = int(truth.max(("lat", "lon")).argmax())
    vmin = float(truth.isel(time=representative).min())
    vmax = float(truth.isel(time=representative).max())
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.15))
    panels = [
        ("Coarse 10 km", fields["coarse"]["value"].isel(time=representative)),
        ("Reference 2.5 km", truth.isel(time=representative)),
        *[(DISPLAY[method], fields[method]["value"].isel(time=representative)) for method in METHODS],
    ]
    image = None
    for index, (title, field) in enumerate(panels):
        axis = axes.flat[index]
        image = axis.imshow(field.values, origin="lower", cmap="magma", vmin=vmin, vmax=vmax, aspect="equal")
        axis.set_title(title)
        axis.set_xticks([])
        axis.set_yticks([])
        axis.text(-0.08, 1.04, chr(97 + index), transform=axis.transAxes, fontsize=8, fontweight="bold")
    metric_axis = axes.flat[7]
    order = list(METHODS)
    values = results.set_index("method").loc[order, "peak_amplitude_mae"]
    colors = ["#9aa0a6", "#7d8790", "#b7a27b", "#6a8caf", "#d45d4c"]
    metric_axis.bar(range(len(order)), values, color=colors)
    metric_axis.set_xticks(
        range(len(order)),
        ["Near.", "Bilin.", "Cons.", "C-QP", "PA-QP"],
        rotation=25,
        ha="right",
        rotation_mode="anchor",
        fontsize=5,
    )
    metric_axis.set_ylabel("Peak amplitude MAE (ug m-3)")
    metric_axis.set_title("48 h peak recovery")
    metric_axis.set_box_aspect(1)
    metric_axis.text(-0.08, 1.04, "h", transform=metric_axis.transAxes, fontsize=8, fontweight="bold")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.91, bottom=0.22, wspace=0.28, hspace=0.30)
    colorbar_axis = fig.add_axes([0.11, 0.10, 0.55, 0.025])
    fig.colorbar(image, cax=colorbar_axis, orientation="horizontal", label="PM2.5 (ug m-3)")
    figure_root = OUTPUT / "figures" / "p3_method_comparison"
    figure_root.parent.mkdir(parents=True, exist_ok=True)
    if require_matplotlib_panel_alignment is not None:
        require_matplotlib_panel_alignment(
            fig,
            json_out=str(figure_root) + ".alignment.json",
            overlay_svg=str(figure_root) + ".alignment.svg",
            exclude_axes=[colorbar_axis],
            tolerance_pt=1.5,
            gutter_tolerance_pt=1.5,
            require_panel_labels=True,
            strict=True,
        )
    fig.savefig(str(figure_root) + ".png", dpi=300)
    fig.savefig(str(figure_root) + ".svg")
    fig.savefig(str(figure_root) + ".pdf")
    fig.savefig(str(figure_root) + ".tiff", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    metrics, experiment_fields = run_experiment()
    plot_results(metrics, experiment_fields)
    print(metrics.to_string(index=False))
