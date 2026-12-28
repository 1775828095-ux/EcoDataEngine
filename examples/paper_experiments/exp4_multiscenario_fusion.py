"""Experiment 4: Multi-Scenario Spatial-Temporal Fusion & Peak Fidelity Evaluation.

Evaluates EcoDataEngine's spatial fusion kernels across 4 distinct spatial scenarios:
  S1: High-resolution PM2.5 multiscale downscaling & soft peak fidelity (10 km -> 2.5 km)
  S2: Terrain-guided External Drift Kriging vs Ordinary Kriging & IDW (60 train / 25 blind val)
  S3: Monitoring network sparsity stress test (10% -> 60% station dropout)
  S4: Spatially heterogeneous urban-plume + background field holdout scatter verification
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot_style import PALETTE, air_metrics, apply_q1_style, label_panel, save_figure
from ecodata.core.pipeline import P3Pipeline
from ecodata.core.schemas import EcoDataBundle
from ecodata.evaluation.p3_metrics import evaluate_downscaling
from ecodata.interface.workflow import TrialRequest
from ecodata.io.structures import StructureRequest
from ecodata.recognition import recognise_file
from ecodata.task import ConversionTaskEngine

OUT = ROOT / "output" / "paper_experiments" / "exp4_fusion"
P3_DATA = ROOT / "examples" / "datasets"
OS_DATA = ROOT / "examples" / "open_source_integration"


def _run_s1_multiscale_peak() -> tuple[pd.DataFrame, dict[str, xr.Dataset]]:
    coarse = xr.load_dataset(P3_DATA / "p3_pm25_coarse_10km_48h.nc", engine="h5netcdf")
    truth = xr.load_dataset(P3_DATA / "p3_pm25_truth_2p5km_48h.nc", engine="h5netcdf")
    train = pd.read_csv(P3_DATA / "p3_pm25_train_stations.csv", parse_dates=["time"])
    validation = pd.read_csv(P3_DATA / "p3_pm25_validation_stations.csv", parse_dates=["time"])

    methods = ("constrained", "adaptive_smoothing", "adaptive_peak", "peak_aware")
    labels = {
        "constrained": "Constrained QP",
        "adaptive_smoothing": "Adaptive Smooth",
        "adaptive_peak": "Adaptive + Peak (Ours)",
        "peak_aware": "Legacy Peak QP",
    }
    rows = []
    fields = {"coarse": coarse, "truth": truth}
    for m in methods:
        t0 = time.perf_counter()
        bundle = P3Pipeline().run(
            EcoDataBundle(coarse.copy(deep=True)), m,
            tuple(truth.lat.values), tuple(truth.lon.values), train,
        )
        elapsed = time.perf_counter() - t0
        ds = bundle.dataset
        fields[m] = ds
        ev = evaluate_downscaling(ds["value"], truth["value"], coarse["value"], validation, 4, 2.5)
        rows.append({"method": m, "label": labels[m], "runtime_s": elapsed, **ev})
    return pd.DataFrame(rows), fields


def _idw_predict(train_x: np.ndarray, train_y: np.ndarray, train_v: np.ndarray, q_x: np.ndarray, q_y: np.ndarray, power: float = 2.0) -> np.ndarray:
    dx = q_x[:, None] - train_x[None, :]
    dy = q_y[:, None] - train_y[None, :]
    dist = np.hypot(dx, dy)
    w = 1.0 / np.maximum(dist, 1.0) ** power
    exact = dist < 1e-6
    out = (w @ train_v) / np.sum(w, axis=1)
    if exact.any():
        r_idx, c_idx = np.where(exact)
        out[r_idx] = train_v[c_idx]
    return out


def _eval_kriging_on_val(grid_ds: xr.Dataset, val_df: pd.DataFrame, var_name: str) -> tuple[np.ndarray, np.ndarray]:
    xs = grid_ds.x.values if "x" in grid_ds.coords else grid_ds.lon.values
    ys = grid_ds.y.values if "y" in grid_ds.coords else grid_ds.lat.values
    vals = grid_ds[var_name].values
    if vals.ndim == 3:
        vals = vals[0]
    xi = np.array([int(np.argmin(np.abs(xs - x))) for x in val_df["x"].to_numpy(float)])
    yi = np.array([int(np.argmin(np.abs(ys - y))) for y in val_df["y"].to_numpy(float)])
    pred = vals[yi, xi]
    obs = val_df["PM25(ug/m3)" if "PM25(ug/m3)" in val_df else "PM25" if "PM25" in val_df else "value"].to_numpy(float)
    return pred, obs


def _run_s2_and_s3_kriging() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    bg_bytes = (OS_DATA / "background_grid.nc").read_bytes()
    dem_bytes = (OS_DATA / "dem_grid.nc").read_bytes()
    bg_bundle, _ = recognise_file("background_grid.nc", bg_bytes)
    dem_bundle, _ = recognise_file("dem_grid.nc", dem_bytes)
    bg = xr.load_dataset(OS_DATA / "background_grid.nc", engine="h5netcdf")
    train_df = pd.read_csv(OS_DATA / "stations_train.csv")
    val_df = pd.read_csv(OS_DATA / "stations_validation.csv")
    val_col = "PM25(ug/m3)" if "PM25(ug/m3)" in train_df.columns else "PM25" if "PM25" in train_df.columns else "value"

    def eval_methods(tr: pd.DataFrame, va: pd.DataFrame) -> dict[str, dict]:
        res = {}
        # 1. Background only
        p_bg, obs = _eval_kriging_on_val(bg, va, "PM25")
        res["Background_Only"] = {"pred": p_bg, "obs": obs, **air_metrics(p_bg, obs)}
        # 2. Pure IDW
        p_idw = _idw_predict(tr["x"].to_numpy(float), tr["y"].to_numpy(float), tr[val_col].to_numpy(float),
                             va["x"].to_numpy(float), va["y"].to_numpy(float))
        res["Pure_IDW"] = {"pred": p_idw, "obs": obs, **air_metrics(p_idw, obs)}

        # Write training subset CSV in memory for EcoDataEngine ConversionTaskEngine (same public route!)
        tr_bytes = tr.to_csv(index=False).encode("utf-8-sig")
        train_bundle, _ = recognise_file("stations_train.csv", tr_bytes)

        # 3. Ordinary Kriging (GSTools via ConversionTaskEngine)
        ok_out = ConversionTaskEngine().execute(
            [bg_bundle, train_bundle, dem_bundle],
            StructureRequest(variable="PM25"),
            TrialRequest(variable="PM25", fusion_method="ordinary_kriging"),
            fuse=True,
        ).output
        p_ok = ok_out.PM25.interp(x=xr.DataArray(va["x"].to_numpy(float), dims="station"),
                                  y=xr.DataArray(va["y"].to_numpy(float), dims="station")).values
        res["Ordinary_Kriging"] = {"pred": p_ok, "obs": obs, "grid": ok_out, **air_metrics(p_ok, obs)}

        # 4. External Drift Kriging with DEM (EcoDataEngine)
        edk_out = ConversionTaskEngine().execute(
            [bg_bundle, train_bundle, dem_bundle],
            StructureRequest(variable="PM25"),
            TrialRequest(variable="PM25", fusion_method="external_drift_kriging", covariates=("elevation",)),
            fuse=True,
        ).output
        p_edk = edk_out.PM25.interp(x=xr.DataArray(va["x"].to_numpy(float), dims="station"),
                                    y=xr.DataArray(va["y"].to_numpy(float), dims="station")).values
        res["External_Drift_Kriging"] = {"pred": p_edk, "obs": obs, "grid": edk_out, **air_metrics(p_edk, obs)}
        return res

    s2_dict = eval_methods(train_df, val_df)
    s2_rows = [{"method": k, "RMSE": v["RMSE"], "MAE": v["MAE"], "NMB": v["NMB"], "R2": v["R2"]} for k, v in s2_dict.items()]

    # S3: Station sparsity dropout stress test (10%, 25%, 40%, 60% dropped across 5 seeds)
    drop_rates = [0.0, 0.15, 0.30, 0.45, 0.60]
    seeds = [7, 19, 31, 53, 89]
    s3_rows = []
    for rate in drop_rates:
        for seed in seeds:
            rng = np.random.default_rng(seed)
            keep_n = max(12, int(round(len(train_df) * (1.0 - rate))))
            sub_tr = train_df.iloc[np.sort(rng.choice(len(train_df), size=keep_n, replace=False))].copy()
            r = eval_methods(sub_tr, val_df)
            for mname, mv in r.items():
                s3_rows.append({"drop_pct": int(round(rate * 100)), "seed": seed, "n_train": keep_n, "method": mname, "RMSE": mv["RMSE"], "R2": mv["R2"]})

    return pd.DataFrame(s2_rows), pd.DataFrame(s3_rows), s2_dict


def run_experiment() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True, exist_ok=True)

    df_s1, s1_fields = _run_s1_multiscale_peak()
    df_s2, df_s3, s2_dict = _run_s2_and_s3_kriging()

    df_s1.to_csv(OUT / "s1_multiscale_peak.csv", index=False)
    df_s2.to_csv(OUT / "s2_terrain_kriging.csv", index=False)
    df_s3.to_csv(OUT / "s3_sparsity_stress.csv", index=False)

    print("=== S1 Multi-Scale Peak Fidelity ===")
    print(df_s1[["method", "rmse", "validation_rmse", "peak_amplitude_mae", "runtime_s"]].to_string(index=False))
    print("\n=== S2 Terrain External Drift Kriging (60 Train / 25 Blind Val) ===")
    print(df_s2.to_string(index=False))
    print("\n=== S3 Sparsity Stress Test (Mean RMSE by Dropout %) ===")
    print(df_s3.groupby(["drop_pct", "method"])["RMSE"].mean().unstack().to_string())

    plot_exp4_figures(df_s1, s1_fields, df_s2, df_s3, s2_dict)


def plot_exp4_figures(df_s1: pd.DataFrame, s1_fields: dict, df_s2: pd.DataFrame, df_s3: pd.DataFrame, s2_dict: dict) -> None:
    apply_q1_style(font_size=8.0)
    fig = plt.figure(figsize=(10.6, 6.2), layout="constrained")
    gs = fig.add_gridspec(2, 2, hspace=0.15, wspace=0.14)

    # Panel (a): Peak hour 2D spatial field comparison (Coarse vs Truth vs Constrained QP vs Adaptive+Peak Ours)
    # Build a crisp 1x4 mini-grid inside gs[0, 0]
    sub_gs = gs[0, 0].subgridspec(2, 2, wspace=0.02, hspace=0.16)
    truth = s1_fields["truth"]["value"]
    hour = int(truth.max(("lat", "lon")).values.argmax())
    panels_2d = [
        ("Coarse (10 km)", s1_fields["coarse"]["value"].isel(time=hour)),
        ("Ref. Truth (2.5 km)", truth.isel(time=hour)),
        ("Constrained QP", s1_fields["constrained"]["value"].isel(time=hour)),
        ("Adaptive + Peak (Ours)", s1_fields["adaptive_peak"]["value"].isel(time=hour)),
    ]
    vmin, vmax = float(truth.isel(time=hour).min()), float(truth.isel(time=hour).max())
    last_im = None
    ax_list = []
    for i, (ttl, fld) in enumerate(panels_2d):
        ax_m = fig.add_subplot(sub_gs[i // 2, i % 2])
        last_im = ax_m.imshow(fld.values, origin="lower", cmap="magma", vmin=vmin, vmax=vmax)
        ax_m.set_title(ttl, fontsize=7.0, pad=3)
        ax_m.set_xticks([]); ax_m.set_yticks([])
        if i == 0:
            ax_m.text(-0.02, 1.15, "(a)  Multi-Scale Peak Spatial Fields", transform=ax_m.transAxes, fontsize=8.5, fontweight="bold", color=PALETTE["dark"])
        ax_list.append(ax_m)
    fig.colorbar(last_im, ax=ax_list, shrink=0.82, pad=0.02, label=r"PM2.5 ($\mu$g m$^{-3}$)")

    # Panel (b): S1 Independent Validation RMSE vs Peak Amplitude MAE trade-off bar chart
    ax = fig.add_subplot(gs[0, 1])
    order_s1 = ["constrained", "adaptive_smoothing", "peak_aware", "adaptive_peak"]
    s1_idx = df_s1.set_index("method").loc[order_s1]
    x = np.arange(len(order_s1))
    w = 0.34
    b1 = ax.bar(x - w / 2, s1_idx["validation_rmse"], width=w, color=PALETTE["sky"], label="Blind Validation RMSE")
    b2 = ax.bar(x + w / 2, s1_idx["peak_amplitude_mae"], width=w, color=PALETTE["vermillion"], label="Peak Amplitude MAE")
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.3, f"{h:.2f}", ha="center", va="bottom", fontsize=6.2)
    ax.set_xticks(x)
    ax.set_xticklabels(["Constrained\nQP", "Adaptive\nSmooth", "Legacy\nPeak QP", "Adaptive +\nPeak (Ours)"], fontsize=7.3)
    ax.set_ylabel(r"Error ($\mu$g m$^{-3}$)")
    ax.set_ylim(0, max(float(s1_idx["peak_amplitude_mae"].max()), float(s1_idx["validation_rmse"].max())) * 1.25)
    label_panel(ax, "b", "Downscaling Accuracy vs Peak Fidelity (S1)")
    ax.legend(loc="upper right", fontsize=6.5)

    # Panel (c): S2 Blind Validation Scatter Plot (1:1 comparison: Ordinary Kriging vs External Drift Kriging)
    ax = fig.add_subplot(gs[1, 0])
    obs_v = s2_dict["Ordinary_Kriging"]["obs"]
    pred_ok = s2_dict["Ordinary_Kriging"]["pred"]
    pred_edk = s2_dict["External_Drift_Kriging"]["pred"]
    pred_idw = s2_dict["Pure_IDW"]["pred"]
    lo = float(min(obs_v.min(), pred_ok.min(), pred_edk.min()) - 2.0)
    hi = float(max(obs_v.max(), pred_ok.max(), pred_edk.max()) + 2.0)
    ax.plot([lo, hi], [lo, hi], color=PALETTE["dark"], ls="--", lw=1.0, label="1:1 Reference")
    ax.scatter(obs_v, pred_idw, s=22, alpha=0.55, color=PALETTE["gray"], marker="^",
               label=f"Pure IDW (RMSE={s2_dict['Pure_IDW']['RMSE']:.2f}, R²={s2_dict['Pure_IDW']['R2']:.2f})")
    ax.scatter(obs_v, pred_ok, s=24, alpha=0.65, color=PALETTE["amber"], marker="s",
               label=f"Ord. Kriging (RMSE={s2_dict['Ordinary_Kriging']['RMSE']:.2f}, R²={s2_dict['Ordinary_Kriging']['R2']:.2f})")
    ax.scatter(obs_v, pred_edk, s=30, alpha=0.88, color=PALETTE["ours"], marker="o",
               label=f"EDK+DEM (RMSE={s2_dict['External_Drift_Kriging']['RMSE']:.2f}, R²={s2_dict['External_Drift_Kriging']['R2']:.2f})")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel(r"Blind Validation Observation ($\mu$g m$^{-3}$)")
    ax.set_ylabel(r"Reconstructed Prediction ($\mu$g m$^{-3}$)")
    label_panel(ax, "c", "Blind Station Validation Scatter (S2: n = 25 Held-Out)")
    ax.legend(loc="upper left", fontsize=6.2)

    # Panel (d): S3 Monitoring Sparsity Stress Test (0% -> 60% Station Dropout)
    ax = fig.add_subplot(gs[1, 1])
    for mname, mlabel, col, marker in [
        ("Background_Only", "Raw Background", PALETTE["gray"], ":"),
        ("Pure_IDW", "Pure IDW", PALETTE["purple"], "^"),
        ("Ordinary_Kriging", "Ordinary Kriging", PALETTE["amber"], "s"),
        ("External_Drift_Kriging", "EDK + Elevation (Ours)", PALETTE["ours"], "o"),
    ]:
        sub = df_s3[df_s3["method"] == mname]
        grp = sub.groupby("drop_pct")["RMSE"]
        xs = np.array(sorted(grp.groups.keys()))
        means = np.array([grp.get_group(k).mean() for k in xs])
        stds = np.array([grp.get_group(k).std() for k in xs])
        ls = "--" if mname == "Background_Only" else "-"
        ax.plot(xs, means, marker=marker if mname != "Background_Only" else None, ls=ls, lw=1.6, ms=4.5, color=col, label=mlabel)
        if mname != "Background_Only":
            ax.fill_between(xs, means - stds, means + stds, color=col, alpha=0.14)
    ax.set_xlabel("Training station dropout rate (%)")
    ax.set_ylabel(r"Blind Validation RMSE ($\mu$g m$^{-3}$)")
    ax.set_xticks([0, 15, 30, 45, 60])
    label_panel(ax, "d", "Network Sparsity Stress Curve (5 Seeds, Mean ± SD)")
    ax.legend(loc="upper left", fontsize=6.3)

    paths = save_figure(fig, OUT, "fig4_spatial_fusion_multiscenario")
    print("Saved Fig 4:", paths)


if __name__ == "__main__":
    run_experiment()
