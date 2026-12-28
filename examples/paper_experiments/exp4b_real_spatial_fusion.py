"""Experiment 4B: Cross-Region Real-Data Spatial Fusion Benchmark.

Evaluates EcoDataEngine's GSTools spatial fusion engine across THREE 100% real-world
spatial environmental datasets (no synthetic fields):
  S4_Real_Basin_Terrain_EDK    : Real Basin Ecology 2015 watershed 56x69 grid (DEM + air_temperature)
  S5_Real_Taiwan_PM25_Network  : Real Taiwan 77-station PM2.5 monitoring network (Nov-Dec 2017, PM10 drift)
  S6_Real_LGHAP_Satellite_AOD  : Real LGHAP 2019-07-15 1km satellite AOD patch under cloud-mask sparsity
"""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyproj import Transformer
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ecodata.engines.fusion import KrigingOptions, SpatialFusionEngine
from plot_style import PALETTE, apply_q1_style, label_panel, save_figure

OUT_DIR = ROOT / "output" / "paper_experiments" / "exp4_fusion"


def _idw(tx: np.ndarray, ty: np.ndarray, tv: np.ndarray, vx: np.ndarray, vy: np.ndarray, power: float = 2.0) -> np.ndarray:
    dx = vx[:, None] - tx[None, :]
    dy = vy[:, None] - ty[None, :]
    d2 = dx * dx + dy * dy + 1e-12
    w = 1.0 / np.power(d2, power / 2.0)
    return (w @ tv) / np.sum(w, axis=1)


def _metrics(pred: np.ndarray, true: np.ndarray) -> dict[str, float]:
    err = pred - true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    r = float(np.corrcoef(pred, true)[0, 1]) if np.std(pred) > 1e-9 and np.std(true) > 1e-9 else 0.0
    return {"RMSE": rmse, "MAE": mae, "R": r}


def run_basin_edk(seeds: tuple[int, ...] = (11, 29, 42)) -> pd.DataFrame:
    ds_b = xr.open_dataset(ROOT / "data/basin_ecology_2013_2017/prepared_v1/standardized.nc")
    dem_raw = ds_b["dem"].isel(time=2).to_numpy()
    temp_raw = ds_b["air_temperature"].isel(time=2).to_numpy()
    lat = ds_b["lat"].to_numpy()
    lon = ds_b["lon"].to_numpy()
    ds_b.close()
    dem_clean = pd.DataFrame(dem_raw).interpolate(axis=1, limit_direction="both").interpolate(axis=0, limit_direction="both").to_numpy()
    mask = np.isfinite(temp_raw) & np.isfinite(dem_raw)
    yy, xx = np.where(mask)
    proj = Transformer.from_crs("EPSG:4326", f"+proj=aeqd +lat_0={lat.mean()} +lon_0={lon.mean()} +datum=WGS84 +units=m", always_xy=True)
    mx, my = proj.transform(lon[xx], lat[yy])
    vals = temp_raw[yy, xx]
    elev = dem_clean[yy, xx]
    eng = SpatialFusionEngine(KrigingOptions(bounded_variogram_fit=True))

    rows = []
    for s in seeds:
        rng = np.random.default_rng(s)
        perm = rng.permutation(len(vals))
        va_idx = perm[:80]
        pool = perm[80:]
        vx, vy, vv, vd = mx[va_idx], my[va_idx], vals[va_idx], elev[va_idx]
        for n_tr in (25, 45, 80, 120):
            tr_idx = pool[:n_tr]
            tx, ty, tv, td = mx[tr_idx], my[tr_idx], vals[tr_idx], elev[tr_idx]
            obs_var = 0.02 * float(np.var(tv))
            p_idw = _idw(tx, ty, tv, vx, vy)
            p_ok, _, _, _ = eng.estimate([tx, ty], tv, [vx, vy], method="ordinary_kriging", split=["train"] * n_tr, observation_error=obs_var)
            p_edk, _, _, _ = eng.estimate(
                [tx, ty], tv, [vx, vy], method="external_drift_kriging",
                drift=td[None, :], target_drift=vd[None, :], split=["train"] * n_tr, observation_error=obs_var,
            )
            for mname, pred in [("IDW", p_idw), ("Ordinary_Kriging", p_ok), ("External_Drift_Kriging", p_edk)]:
                rows.append({"dataset": "Basin_Ecology_Temp", "seed": s, "n_train": n_tr, "method": mname, **_metrics(pred, vv)})
    return pd.DataFrame(rows)


def run_taiwan_network(seeds: tuple[int, ...] = (11, 29, 42, 77)) -> pd.DataFrame:
    pm = pd.read_csv(ROOT / "data/taiwan_2017_zenodo4420335/provisional_members/zhang_data/pm25_taiwan/Taiwan_PM_2017.csv")
    st = pd.read_csv(ROOT / "data/taiwan_2017_zenodo4420335/provisional_members/zhang_data/pm25_taiwan/StationInfo.csv")
    m = pm.merge(st, left_on="stn_eng", right_on="SiteEngName").dropna(subset=["PM2.5", "PM10"])
    m["DT"] = pd.to_datetime(m["DT"])
    ep = m[m["DT"].dt.month.isin([11, 12])]
    st_agg = ep.groupby(["stn_eng", "Lon", "Lat"], as_index=False)[["PM2.5", "PM10"]].mean()
    proj = Transformer.from_crs("EPSG:4326", f"+proj=aeqd +lat_0={st_agg['Lat'].mean()} +lon_0={st_agg['Lon'].mean()} +datum=WGS84 +units=m", always_xy=True)
    mx, my = proj.transform(st_agg["Lon"].to_numpy(), st_agg["Lat"].to_numpy())
    pm25 = st_agg["PM2.5"].to_numpy()
    pm10 = st_agg["PM10"].to_numpy()
    eng = SpatialFusionEngine(KrigingOptions(bounded_variogram_fit=True))

    rows = []
    for s in seeds:
        rng = np.random.default_rng(s)
        perm = rng.permutation(len(st_agg))
        tr_i, va_i = perm[:52], perm[52:]
        tx, ty, tv, td = mx[tr_i], my[tr_i], pm25[tr_i], pm10[tr_i]
        vx, vy, vv, vd = mx[va_i], my[va_i], pm25[va_i], pm10[va_i]
        obs_var = 0.08 * float(np.var(tv))
        p_idw = _idw(tx, ty, tv, vx, vy)
        p_ok, _, _, _ = eng.estimate([tx, ty], tv, [vx, vy], method="ordinary_kriging", split=["train"] * len(tr_i), observation_error=obs_var)
        p_edk, _, _, _ = eng.estimate(
            [tx, ty], tv, [vx, vy], method="external_drift_kriging",
            drift=td[None, :], target_drift=vd[None, :], split=["train"] * len(tr_i), observation_error=obs_var,
        )
        for mname, pred in [("IDW", p_idw), ("Ordinary_Kriging", p_ok), ("External_Drift_Kriging", p_edk)]:
            rows.append({"dataset": "Taiwan_77Stn_PM25", "seed": s, "n_train": len(tr_i), "method": mname, **_metrics(pred, vv)})
    return pd.DataFrame(rows)


def run_lghap_gapfill(seeds: tuple[int, ...] = (11, 29, 42)) -> pd.DataFrame:
    ds_l = xr.open_dataset(ROOT / "data/lghap2019_official_subset/LGHAP.AOD.D001.A20190715.nc")
    sub_l = ds_l["AOD"].isel(lat=slice(1400, 1450), lon=slice(4800, 4850))
    aod = sub_l.to_numpy().copy()
    la, lo = sub_l["lat"].to_numpy(), sub_l["lon"].to_numpy()
    ds_l.close()
    ly, lx = np.where(np.isfinite(aod))
    proj = Transformer.from_crs("EPSG:4326", f"+proj=aeqd +lat_0={la.mean()} +lon_0={lo.mean()} +datum=WGS84 +units=m", always_xy=True)
    mx, my = proj.transform(lo[lx], la[ly])
    vals = aod[ly, lx]
    eng = SpatialFusionEngine(KrigingOptions(bounded_variogram_fit=True))

    rows = []
    for s in seeds:
        rng = np.random.default_rng(s)
        perm = rng.permutation(len(vals))
        va_i = perm[:120]
        pool = perm[120:]
        vx, vy, vv = mx[va_i], my[va_i], vals[va_i]
        for n_tr in (40, 80, 140):
            tr_i = pool[:n_tr]
            tx, ty, tv = mx[tr_i], my[tr_i], vals[tr_i]
            obs_var = 0.05 * float(np.var(tv))
            p_idw = _idw(tx, ty, tv, vx, vy)
            p_ok, _, _, _ = eng.estimate([tx, ty], tv, [vx, vy], method="ordinary_kriging", split=["train"] * n_tr, observation_error=obs_var)
            for mname, pred in [("IDW", p_idw), ("Ordinary_Kriging", p_ok)]:
                rows.append({"dataset": "LGHAP_Satellite_AOD", "seed": s, "n_train": n_tr, "method": mname, **_metrics(pred, vv)})
    return pd.DataFrame(rows)


def run_experiment() -> pd.DataFrame:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_all = pd.concat([run_basin_edk(), run_taiwan_network(), run_lghap_gapfill()], ignore_index=True)
    df_all.to_csv(OUT_DIR / "s4_s6_real_spatial_fusion.csv", index=False)
    plot_real_fusion(df_all)
    summary = df_all.groupby(["dataset", "n_train", "method"], as_index=False)[["RMSE", "MAE", "R"]].mean()
    print(summary.round(4).to_string(index=False))
    return df_all


def plot_real_fusion(df: pd.DataFrame) -> None:
    apply_q1_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4))

    # Panel a: Real Basin Ecology (n_train curve: IDW vs OK vs EDK with real 30m DEM)
    ax = axes[0]
    b = df[df["dataset"] == "Basin_Ecology_Temp"].groupby(["n_train", "method"], as_index=False)[["RMSE", "R"]].mean()
    for m, lbl, col, mk in [
        ("IDW", "Pure IDW", PALETTE["gray"], "s"),
        ("Ordinary_Kriging", "Ordinary Kriging", PALETTE["amber"], "^"),
        ("External_Drift_Kriging", "EcoDataEngine EDK (Real DEM)", PALETTE["ours"], "o"),
    ]:
        sub = b[b["method"] == m].sort_values("n_train")
        ax.plot(sub["n_train"], sub["RMSE"], marker=mk, color=col, linewidth=2.0 if "EDK" in m else 1.5, label=lbl)
    ax.set_xlabel("Training Grid Samples (Held-out N = 80)")
    ax.set_ylabel("Air Temperature Holdout RMSE ($^\\circ$C)")
    ax.set_title("S4: Real Basin Ecology DEM -> Temp", fontsize=10)
    ax.legend(loc="upper right", fontsize=7.6)
    label_panel(ax, "a")

    # Panel b: Real Taiwan 77-Station Monitoring Network (Nov-Dec 2017)
    ax = axes[1]
    t = df[df["dataset"] == "Taiwan_77Stn_PM25"].groupby("method", as_index=False)[["RMSE", "MAE", "R"]].agg(["mean", "std"])
    methods = ["IDW", "Ordinary_Kriging", "External_Drift_Kriging"]
    mlbls = ["Pure IDW", "OK\n(Obs Var)", "EDK\n(PM10 Covariate)"]
    cols = [PALETTE["gray"], PALETTE["amber"], PALETTE["ours"]]
    means = [float(t.loc[t["method"] == m, ("RMSE", "mean")].iloc[0]) for m in methods]
    stds = [float(t.loc[t["method"] == m, ("RMSE", "std")].iloc[0]) for m in methods]
    bars = ax.bar(np.arange(len(methods)), means, yerr=stds, capsize=4, color=cols, edgecolor="black", linewidth=0.6, width=0.52)
    for bar, v, sd in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2, v + sd + 0.14, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(np.arange(len(methods)))
    ax.set_xticklabels(mlbls, fontsize=8.5)
    ax.set_ylim(0, max(m + s for m, s in zip(means, stds)) * 1.24)
    ax.set_ylabel("Unseen Station PM$_{2.5}$ RMSE ($\\mu$g m$^{-3}$)")
    ax.set_title("S5: Real Taiwan 77-Station Air Quality", fontsize=10)
    label_panel(ax, "b")

    # Panel c: Real LGHAP 2019-07-15 1km Satellite AOD Cloud Gap-Fill
    ax = axes[2]
    lg = df[df["dataset"] == "LGHAP_Satellite_AOD"].groupby(["n_train", "method"], as_index=False)[["RMSE", "MAE"]].mean()
    for m, lbl, col, mk in [
        ("IDW", "Pure IDW", PALETTE["gray"], "s"),
        ("Ordinary_Kriging", "EcoDataEngine OK (Bounded)", PALETTE["ours"], "o"),
    ]:
        sub = lg[lg["method"] == m].sort_values("n_train")
        ax.plot(sub["n_train"], sub["RMSE"], marker=mk, color=col, linewidth=2.0 if "Kriging" in m else 1.5, label=lbl)
    ax.set_xlabel("Clear Satellite Pixels Used (2,500-px patch)")
    ax.set_ylabel("Holdout AOD RMSE (dimensionless)")
    ax.set_title("S6: Real LGHAP 2019 1km AOD Gap-Fill", fontsize=10)
    ax.legend(loc="upper right", fontsize=8.0)
    label_panel(ax, "c")

    fig.tight_layout()
    save_figure(fig, OUT_DIR, "fig4b_real_spatial_fusion")


if __name__ == "__main__":
    run_experiment()
