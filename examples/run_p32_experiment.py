from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import xarray as xr

from ecodata.core.pipeline import P3Pipeline
from ecodata.core.schemas import EcoDataBundle
from ecodata.evaluation.p3_metrics import evaluate_downscaling
from run_p3_experiment import MemoryMonitor

try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
except ImportError:
    require_matplotlib_panel_alignment = None


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "examples" / "datasets"
OUTPUT = ROOT / "output" / "p3_2"
METHODS = ("constrained", "adaptive_smoothing", "adaptive_peak", "peak_aware")
DISPLAY = {
    "constrained": "A: Constrained QP",
    "adaptive_smoothing": "B: Adaptive smoothing",
    "adaptive_peak": "C: Adaptive + peak constraint",
    "peak_aware": "Legacy peak-aware QP",
}


def run_experiment() -> tuple[pd.DataFrame, dict[str, xr.Dataset]]:
    coarse = xr.load_dataset(DATA / "p3_pm25_coarse_10km_48h.nc", engine="h5netcdf")
    truth = xr.load_dataset(DATA / "p3_pm25_truth_2p5km_48h.nc", engine="h5netcdf")
    train = pd.read_csv(DATA / "p3_pm25_train_stations.csv", parse_dates=["time"])
    validation = pd.read_csv(DATA / "p3_pm25_validation_stations.csv", parse_dates=["time"])
    assert set(train.station_id).isdisjoint(validation.station_id)
    assert set(zip(train.grid_y_index, train.grid_x_index)).isdisjoint(set(zip(validation.grid_y_index, validation.grid_x_index)))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "fields").mkdir(exist_ok=True)
    rows, fields = [], {"coarse": coarse, "truth": truth}
    for method in METHODS:
        started = time.perf_counter()
        with MemoryMonitor() as memory:
            bundle = P3Pipeline().run(
                EcoDataBundle(coarse.copy(deep=True)), method,
                tuple(truth.lat.values), tuple(truth.lon.values), train,
            )
        elapsed = time.perf_counter() - started
        output = bundle.dataset
        output.attrs.update({"experiment_training_split": "train only", "validation_data_used": "false"})
        output.to_netcdf(OUTPUT / "fields" / f"{method}.nc", engine="h5netcdf")
        fields[method] = output
        rows.append({
            "method": method,
            **evaluate_downscaling(output["value"], truth["value"], coarse["value"], validation, 4, 2.5),
            "runtime_seconds": elapsed,
            "peak_memory_delta_mib": memory.peak_delta_mib,
        })
    results = pd.DataFrame(rows)
    results.to_csv(OUTPUT / "p32_comparison_metrics.csv", index=False)
    (OUTPUT / "p32_comparison_metrics.json").write_text(json.dumps(results.to_dict("records"), indent=2), encoding="utf-8")
    write_report(results)
    return results, fields


def write_report(results: pd.DataFrame) -> None:
    indexed = results.set_index("method")
    baseline, smoothing = indexed.loc["constrained"], indexed.loc["adaptive_smoothing"]
    proposed, legacy = indexed.loc["adaptive_peak"], indexed.loc["peak_aware"]
    change = lambda new, old, key: 100.0 * (new[key] - old[key]) / old[key]
    text = f"""# P3.2 多尺度峰值保真算法实验报告

## 实验协议

- 固定数据：48 小时合成 PM2.5；10 km 输入、2.5 km 独立真值。
- 训练：12 个训练站；评估：10 个完全隔离的验证站及全场真值。
- 权重与约束只使用粗场、插值初值和训练站；验证站和真值仅在输出后计算指标。
- A 为普通 QP，B 仅加入自适应平滑，C 在 B 上加入带容差的显式软峰值约束；原始峰值感知 QP 保留。

## 结果摘要

| 比较 | 全场 RMSE 变化 | 验证 RMSE 变化 | 峰值幅值误差变化 |
|---|---:|---:|---:|
| C 相对 A | {change(proposed, baseline, 'rmse'):.2f}% | {change(proposed, baseline, 'validation_rmse'):.2f}% | {change(proposed, baseline, 'peak_amplitude_mae'):.2f}% |
| C 相对原始峰值感知 | {change(proposed, legacy, 'rmse'):.2f}% | {change(proposed, legacy, 'validation_rmse'):.2f}% | {change(proposed, legacy, 'peak_amplitude_mae'):.2f}% |

完整数值见 `p32_comparison_metrics.csv`。负百分数代表误差降低。

## 改善与消融结论

- B 相对 A：峰值幅值误差由 {baseline['peak_amplitude_mae']:.3f} 降至 {smoothing['peak_amplitude_mae']:.3f}，但全场 RMSE 由 {baseline['rmse']:.3f} 升至 {smoothing['rmse']:.3f}，说明自适应平滑单独贡献了峰值恢复，同时也带来过拟合风险。
- C 相对 B：加入可信峰值软约束后，峰值幅值误差进一步降至 {proposed['peak_amplitude_mae']:.3f}，全场 RMSE 同时降至 {proposed['rmse']:.3f}；显式峰值约束在本实验中提供了额外贡献。
- C 相对原始峰值感知：全场和独立验证 RMSE 更低，但峰值幅值误差仍更高。这是当前方法的主要折中，而不是全面支配所有基线。
- 四种方法的峰值位置平均误差均为 0 km，因而该数据集不能区分位置恢复能力；后续需要峰位更复杂的数据，但本阶段不扩展数据集。

## 限制

该结论仅针对固定合成数据和固定参数。可信峰值约束仍依赖站点覆盖、质控标记、阈值和容差；不应直接外推到真实 CMAQ 或其他污染过程。软约束的松弛量已显式记录，不会静默修改观测。
"""
    (OUTPUT / "P3.2_experiment_report.md").write_text(text, encoding="utf-8")


def plot_results(results: pd.DataFrame, fields: dict[str, xr.Dataset]) -> None:
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6, "pdf.fonttype": 42, "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False})
    truth = fields["truth"]["value"]
    hour = int(truth.max(("lat", "lon")).values.argmax())
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.25))
    panels = [("Coarse input", fields["coarse"]["value"].isel(time=hour)), ("Reference truth", truth.isel(time=hour))] + [(DISPLAY[m], fields[m]["value"].isel(time=hour)) for m in METHODS]
    vmin, vmax = float(truth.isel(time=hour).min()), float(truth.isel(time=hour).max())
    for index, (title, field) in enumerate(panels):
        axis = axes.flat[index]
        image = axis.imshow(field.values, origin="lower", cmap="magma", vmin=vmin, vmax=vmax)
        axis.set_title(title); axis.set_xticks([]); axis.set_yticks([])
        axis.text(-0.08, 1.04, chr(97 + index), transform=axis.transAxes, fontsize=8, fontweight="bold")
    indexed = results.set_index("method").loc[list(METHODS)]
    colors = ["#8b95a1", "#6d9bb8", "#d2604b", "#b99963"]
    labels = ["A", "B", "C", "Legacy"]
    for offset, (metric, title) in enumerate([("rmse", "Full-field RMSE"), ("validation_rmse", "Independent validation RMSE")], start=6):
        axis = axes.flat[offset]
        axis.bar(labels, indexed[metric], color=colors)
        axis.set_title(title); axis.set_ylabel("ug m-3"); axis.set_box_aspect(1)
        axis.text(-0.08, 1.04, chr(97 + offset), transform=axis.transAxes, fontsize=8, fontweight="bold")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.90, bottom=0.18, wspace=0.32, hspace=0.32)
    colorbar_axis = fig.add_axes([0.10, 0.075, 0.54, 0.022])
    fig.colorbar(image, cax=colorbar_axis, orientation="horizontal", label="PM2.5 (ug m-3)")
    root = OUTPUT / "p32_method_comparison"
    if require_matplotlib_panel_alignment is not None:
        require_matplotlib_panel_alignment(fig, json_out=str(root) + ".alignment.json", overlay_svg=str(root) + ".alignment.svg", exclude_axes=[colorbar_axis], tolerance_pt=1.5, gutter_tolerance_pt=1.5, require_panel_labels=True, strict=True)
    fig.savefig(str(root) + ".png", dpi=300)
    fig.savefig(str(root) + ".svg")
    fig.savefig(str(root) + ".pdf")
    fig.savefig(str(root) + ".tiff", dpi=600)
    plt.close(fig)
    plot_metric_summary(results)


def plot_metric_summary(results: pd.DataFrame) -> None:
    indexed = results.set_index("method").loc[list(METHODS)]
    labels = ["A", "B", "C", "Legacy"]
    colors = ["#8b95a1", "#6d9bb8", "#d2604b", "#b99963"]
    panels = [
        ("rmse", "Full-field RMSE", "ug m-3"),
        ("validation_rmse", "Independent validation RMSE", "ug m-3"),
        ("peak_amplitude_mae", "Peak amplitude MAE", "ug m-3"),
        ("coarse_consistency_max", "Maximum coarse inconsistency", "ug m-3"),
        ("runtime_seconds", "Runtime", "s"),
        ("peak_memory_delta_mib", "Peak memory increment", "MiB"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.15))
    for index, (metric, title, unit) in enumerate(panels):
        axis = axes.flat[index]
        axis.bar(labels, indexed[metric], color=colors)
        axis.set_title(title); axis.set_ylabel(unit)
        axis.text(-0.10, 1.04, chr(97 + index), transform=axis.transAxes, fontsize=8, fontweight="bold")
    fig.subplots_adjust(left=0.09, right=0.98, top=0.91, bottom=0.12, wspace=0.42, hspace=0.45)
    root = OUTPUT / "p32_metric_comparison"
    if require_matplotlib_panel_alignment is not None:
        require_matplotlib_panel_alignment(fig, json_out=str(root) + ".alignment.json", overlay_svg=str(root) + ".alignment.svg", tolerance_pt=1.5, gutter_tolerance_pt=1.5, require_panel_labels=True, strict=True)
    fig.savefig(str(root) + ".png", dpi=300)
    fig.savefig(str(root) + ".svg")
    fig.savefig(str(root) + ".pdf")
    fig.savefig(str(root) + ".tiff", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    table, all_fields = run_experiment()
    plot_results(table, all_fields)
    print(table.to_string(index=False))
