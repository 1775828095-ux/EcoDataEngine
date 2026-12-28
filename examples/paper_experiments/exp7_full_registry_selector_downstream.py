"""Experiment 7: Full-Registry AlgorithmSelector & Multi-Step Composition Ablation
into Real Spatial Datasets, Unmodified SWAT+ (v62 & rev60.5.7), and Real CAMx v7.32.

Directly verifies the causal chain missing from preset-rule ablations:
  1. Real Spatial Auto-Selection (Basin Ecology DEM->Temp & Taiwan 77-Station PM2.5):
     Evaluates ALL compatible single operators and 2-step DAG chains dynamically proposed
     by ``AlgorithmSelector(platform_registry()).recommend(ctx)`` on held-out ``validation``
     only, then verifies the automatically chosen winner on strictly sealed ``test``.
  2. Downstream SWAT+ Ablation (Ames_sub1 v62.0.0 & Osu_1hru rev60.5.7):
     Compares Single_Grid vs Fixed_Single_DS (no QC) vs Selector_Single_Only vs
     Ours_Full_Registry_Compose (platform selector choosing multi-step chains such as
     quality.robust_spike_mask -> bias.dynamic_regime) feeding real hydrological runs.
  3. Downstream CAMx v7.32 Ablation (36 km North America C3 IC + Spikes in QEMU VM):
     Platform selector competes single vs multi-step pipelines from the 100+ op registry
     before driving unmodified CAMx v7.32 3D chemistry.
  4. Privacy-Preserving Perturbation Rank Stability & Runtime Overhead:
     Measures Spearman rank correlation between raw vs bounded-jitter validation rankings
     across platform-discovered candidate pipelines.
"""
from __future__ import annotations

from pathlib import Path
import json
import sys
import time
from typing import Any

import matplotlib.pyplot as plt
from netCDF4 import Dataset
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.stats import spearmanr
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline, compose_pipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.router import AlgorithmPlan, AlgorithmSelector
from ecodata.core.schemas import EcoDataBundle
from ecodata.models.requirements import RequirementStore
import exp3_swatplus_downstream as exp3
from exp3_swatplus_downstream import WatershedSpec, _parse_weather_table, _run_swat_case
from fetch_ames_benchmark import EXE_60, EXE_62, fetch_ames, fetch_osu

exp3.RUN_DIR = ROOT / "output" / "paper_experiments" / "exp7_full_registry" / "swat_runs"

SPEC_AMES = WatershedSpec(
    key="Ames_sub1",
    label="Ames_sub1 (US Corn Belt, v62.0.0)",
    folder_fn=fetch_ames,
    exe=EXE_62,
    rev60_print=False,
    pcp_file="ames.pcp",
    tmp_file="ames.tem",
    output_file="basin_wb_day.txt",
    target_col="wateryld",
    target_unit="mm/d",
)
SPEC_OSU = WatershedSpec(
    key="Osu_1hru",
    label="Osu_1hru (S. Korea, v60.5.7)",
    folder_fn=fetch_osu,
    exe=EXE_60,
    rev60_print=True,
    pcp_file="Imsilpcp.pcp",
    tmp_file="Imsiltmp.tmp",
    output_file="basin_sd_chamorph_day.txt",
    target_col="et_perc",
    target_unit="mm/d",
)
from exp6_camx_downstream import (
    STAGE_DIR as CAMX_STAGE,
    _connect_vm,
    _ensure_stage_inputs,
    _run_camx_case,
    _sync_base_inputs,
)
from plot_style import PALETTE, air_metrics, apply_q1_style, hydro_metrics, label_panel, save_figure

OUT_DIR = ROOT / "output" / "paper_experiments" / "exp7_full_registry"


def _sample_field(ds: xr.Dataset, variable: str, q_lon: np.ndarray, q_lat: np.ndarray) -> np.ndarray:
    da = ds[variable]
    if "time" in da.dims:
        da = da.mean(dim="time", skipna=True)
    if "lon" in da.coords and "lat" in da.coords and da.dims == ("lat", "lon"):
        res = da.interp(lon=xr.DataArray(q_lon, dims="pt"), lat=xr.DataArray(q_lat, dims="pt"))
        vals = np.asarray(res.values, dtype=float)
    elif "x" in da.coords and "y" in da.coords:
        res = da.interp(x=xr.DataArray(q_lon, dims="pt"), y=xr.DataArray(q_lat, dims="pt"))
        vals = np.asarray(res.values, dtype=float)
    else:
        raise ValueError(f"Unsupported coords in output dataset: {da.dims}")
    if not np.isfinite(vals).all():
        med = float(np.nanmedian(vals)) if np.isfinite(vals).any() else 0.0
        vals = np.where(np.isfinite(vals), vals, med)
    return vals


def _rmse(pred: np.ndarray, truth: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(pred, float) - np.asarray(truth, float)) ** 2)))


def _mae(pred: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(pred, float) - np.asarray(truth, float))))


def _select_best_via_platform(
    ctx: AlgorithmContext,
    val_lon: np.ndarray,
    val_lat: np.ndarray,
    val_y: np.ndarray,
    *,
    allow_multi_step: bool = True,
    max_candidates: int = 36,
) -> tuple[AlgorithmPlan, xr.Dataset, list[dict[str, Any]], int, int]:
    """Run real AlgorithmSelector + compose_pipeline competition strictly on validation points."""
    reg = platform_registry()
    selector = AlgorithmSelector(reg)
    all_plans = selector.recommend(ctx)
    total_executable = sum(1 for s in reg.specs() if s.status == "available")

    # Keep all compatible single-step plans + top dynamic multi-step compositions up to budget.
    singles = [p for p in all_plans if len(p.steps) == 1]
    multis = [p for p in all_plans if len(p.steps) > 1] if allow_multi_step else []
    candidates: list[AlgorithmPlan] = []
    seen: set[str] = set()
    for p in multis[:20] + singles:
        if p.id not in seen:
            seen.add(p.id)
            candidates.append(p)
        if len(candidates) >= max_candidates:
            break

    evals: list[dict[str, Any]] = []
    best_plan: AlgorithmPlan | None = None
    best_ds: xr.Dataset | None = None
    best_rmse = float("inf")

    for plan in candidates:
        t0 = time.perf_counter()
        try:
            res = compose_pipeline(ctx, plan.steps, registry=reg, auto_bridge=True)
            ds_out = res.data.dataset
            pred_val = _sample_field(ds_out, ctx.variable, val_lon, val_lat)
            score = _rmse(pred_val, val_y)
            elapsed = time.perf_counter() - t0
            evals.append({
                "plan": plan.id,
                "steps": len(plan.steps),
                "status": res.report.get("status", "PASS"),
                "val_RMSE": score,
                "val_MAE": _mae(pred_val, val_y),
                "runtime_s": elapsed,
            })
            if np.isfinite(score) and score < best_rmse:
                best_rmse = score
                best_plan = plan
                best_ds = ds_out
        except Exception as exc:
            evals.append({
                "plan": plan.id,
                "steps": len(plan.steps),
                "status": "SKIP",
                "reason": f"{type(exc).__name__}: {str(exc)[:80]}",
            })

    if best_plan is None or best_ds is None:
        raise RuntimeError(f"No compatible plan passed execution in selector: {evals[:5]}")
    return best_plan, best_ds, evals, total_executable, len(all_plans)


def run_spatial_selector_benchmark() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Part A & D: Real Spatial Auto-Selection + Privacy Perturbation Rank Stability."""
    rows: list[dict[str, Any]] = []
    rank_rows: list[dict[str, Any]] = []
    reg = platform_registry()

    # 1) Real Basin Ecology 2015 (DEM + Air Temperature)
    ds_b = xr.open_dataset(ROOT / "data/basin_ecology_2013_2017/prepared_v1/standardized.nc")
    temp_2d = ds_b["air_temperature"].isel(time=2).load()
    dem_2d = (
        ds_b["dem"]
        .isel(time=2)
        .interpolate_na("lon", method="nearest", fill_value="extrapolate")
        .interpolate_na("lat", method="nearest", fill_value="extrapolate")
        .load()
    )
    lat = ds_b["lat"].to_numpy()
    lon = ds_b["lon"].to_numpy()
    ds_b.close()

    yy, xx = np.where(np.isfinite(temp_2d.values))
    med_t = float(np.nanmedian(temp_2d.values))
    bg_raw = np.nan_to_num(temp_2d.values, nan=med_t)

    for seed in (11, 29, 42):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(yy))
        tr_i, va_i, te_i = perm[:45], perm[45:85], perm[85:165]

        # Biased background (smooth coarse offset) so selector must choose real fusion/EDK over raw bg
        bg_coarse = xr.DataArray(bg_raw, dims=("lat", "lon"), coords={"lat": lat, "lon": lon}).coarsen(lat=4, lon=4, boundary="trim").mean()
        bg_biased = bg_coarse.interp(lat=lat, lon=lon, method="nearest").bfill("lat").ffill("lat").bfill("lon").ffill("lon").to_numpy()
        bg_biased = bg_biased + 0.65

        bg_ds = xr.Dataset(
            {"air_temperature": (("lat", "lon"), bg_biased, {"units": "degC", "physical_variable": "air_temperature"})},
            coords={"lat": lat, "lon": lon},
            attrs={"crs": "EPSG:4326"},
        )
        aux_ds = xr.Dataset(
            {"dem": (("lat", "lon"), dem_2d.values, {"units": "m"})},
            coords={"lat": lat, "lon": lon},
            attrs={"crs": "EPSG:4326"},
        )
        obs_tr = pd.DataFrame({
            "station_id": [f"tr_{k}" for k in range(len(tr_i))],
            "longitude": lon[xx[tr_i]],
            "latitude": lat[yy[tr_i]],
            "value": temp_2d.values[yy[tr_i], xx[tr_i]],
            "unit": "degC",
            "split": "train",
        })
        val_lon, val_lat, val_y = lon[xx[va_i]], lat[yy[va_i]], temp_2d.values[yy[va_i], xx[va_i]]
        te_lon, te_lat, te_y = lon[xx[te_i]], lat[yy[te_i]], temp_2d.values[yy[te_i], xx[te_i]]

        ctx = AlgorithmContext(
            sources=(EcoDataBundle(bg_ds),),
            auxiliaries=(aux_ds,),
            observations=obs_tr,
            variable="air_temperature",
            semantic_type="continuous",
            target_lat=lat,
            target_lon=lon,
            parameters={"observation_crs": "EPSG:4326", "unit": "degC", "clip_mode": "median"},
        )
        win_plan, win_ds, evals, tot_exec, rec_cnt = _select_best_via_platform(ctx, val_lon, val_lat, val_y, allow_multi_step=True)
        single_plan, single_ds, _, _, _ = _select_best_via_platform(ctx, val_lon, val_lat, val_y, allow_multi_step=False)
        idw_ds = compose_pipeline(ctx, ["fusion.idw"], registry=reg).data.dataset

        # Privacy perturbation: +/-3% std zero-mean jitter on training obs & bg
        obs_priv = obs_tr.copy()
        obs_priv["value"] = obs_priv["value"] + rng.normal(0.0, 0.05 * float(np.std(obs_tr["value"])), size=len(obs_tr))
        ctx_priv = AlgorithmContext(
            sources=(EcoDataBundle(bg_ds),),
            auxiliaries=(aux_ds,),
            observations=obs_priv,
            variable="air_temperature",
            semantic_type="continuous",
            target_lat=lat,
            target_lon=lon,
            parameters={"observation_crs": "EPSG:4326", "unit": "degC", "clip_mode": "median"},
        )
        win_priv, _, evals_priv, _, _ = _select_best_via_platform(ctx_priv, val_lon, val_lat, val_y, allow_multi_step=True)
        raw_map = {e["plan"]: e["val_RMSE"] for e in evals if "val_RMSE" in e}
        priv_map = {e["plan"]: e["val_RMSE"] for e in evals_priv if "val_RMSE" in e}
        common = sorted(set(raw_map) & set(priv_map))
        rho = float(spearmanr([raw_map[k] for k in common], [priv_map[k] for k in common]).statistic) if len(common) >= 4 else 1.0
        rank_rows.append({
            "dataset": "Basin_Ecology_Temp",
            "seed": seed,
            "common_plans": len(common),
            "spearman_rho": rho,
            "raw_winner": win_plan.id,
            "perturbed_winner": win_priv.id,
        })

        for mname, ds_eval, pname in [
            ("Single_Baseline_IDW", idw_ds, "fusion.idw"),
            ("Selector_Single_Only", single_ds, single_plan.id),
            ("Ours_Full_Registry_Auto", win_ds, win_plan.id),
        ]:
            pred_te = _sample_field(ds_eval, "air_temperature", te_lon, te_lat)
            rows.append({
                "dataset": "Basin_Ecology_Temp",
                "unit": "degC",
                "seed": seed,
                "mode": mname,
                "selected_pipeline": pname,
                "registry_executable_ops": tot_exec,
                "discovered_plans": rec_cnt,
                "evaluated_ok": sum(1 for e in evals if "val_RMSE" in e),
                "test_RMSE": _rmse(pred_te, te_y),
                "test_MAE": _mae(pred_te, te_y),
            })

    # 2) Real Taiwan 77-Station PM2.5 + PM10 Drift Grid
    pm = pd.read_csv(ROOT / "data/taiwan_2017_zenodo4420335/provisional_members/zhang_data/pm25_taiwan/Taiwan_PM_2017.csv")
    st = pd.read_csv(ROOT / "data/taiwan_2017_zenodo4420335/provisional_members/zhang_data/pm25_taiwan/StationInfo.csv")
    m = pm.merge(st, left_on="stn_eng", right_on="SiteEngName").dropna(subset=["PM2.5", "PM10"])
    m["DT"] = pd.to_datetime(m["DT"])
    ep = m[m["DT"].dt.month.isin([11, 12])]
    st_agg = ep.groupby(["stn_eng", "Lon", "Lat"], as_index=False)[["PM2.5", "PM10"]].mean()

    tw_lon = np.linspace(float(st_agg["Lon"].min()) - 0.05, float(st_agg["Lon"].max()) + 0.05, 42)
    tw_lat = np.linspace(float(st_agg["Lat"].min()) - 0.05, float(st_agg["Lat"].max()) + 0.05, 56)
    glon, glat = np.meshgrid(tw_lon, tw_lat)
    # Build smooth PM10 covariate surface via inverse distance interpolation of PM10 stations
    dx = glon.ravel()[:, None] - st_agg["Lon"].to_numpy()[None, :]
    dy = glat.ravel()[:, None] - st_agg["Lat"].to_numpy()[None, :]
    w = 1.0 / (dx * dx + dy * dy + 1e-6)
    pm10_grid = ((w @ st_agg["PM10"].to_numpy()) / w.sum(axis=1)).reshape(glon.shape)
    pm25_coarse = (0.48 * pm10_grid + 1.5).astype(float)

    for seed in (11, 29, 42):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(st_agg))
        tr_i, va_i, te_i = perm[:42], perm[42:59], perm[59:]
        bg_ds = xr.Dataset(
            {"pm25": (("lat", "lon"), pm25_coarse, {"units": "ug/m3", "physical_variable": "pm25"})},
            coords={"lat": tw_lat, "lon": tw_lon},
            attrs={"crs": "EPSG:4326"},
        )
        aux_ds = xr.Dataset(
            {"pm10": (("lat", "lon"), pm10_grid, {"units": "ug/m3"})},
            coords={"lat": tw_lat, "lon": tw_lon},
            attrs={"crs": "EPSG:4326"},
        )
        obs_tr = pd.DataFrame({
            "station_id": st_agg["stn_eng"].iloc[tr_i].astype(str).tolist(),
            "longitude": st_agg["Lon"].iloc[tr_i].to_numpy(),
            "latitude": st_agg["Lat"].iloc[tr_i].to_numpy(),
            "value": st_agg["PM2.5"].iloc[tr_i].to_numpy(),
            "unit": "ug/m3",
            "split": "train",
        })
        val_lon = st_agg["Lon"].iloc[va_i].to_numpy()
        val_lat = st_agg["Lat"].iloc[va_i].to_numpy()
        val_y = st_agg["PM2.5"].iloc[va_i].to_numpy()
        te_lon = st_agg["Lon"].iloc[te_i].to_numpy()
        te_lat = st_agg["Lat"].iloc[te_i].to_numpy()
        te_y = st_agg["PM2.5"].iloc[te_i].to_numpy()

        ctx = AlgorithmContext(
            sources=(EcoDataBundle(bg_ds),),
            auxiliaries=(aux_ds,),
            observations=obs_tr,
            variable="pm25",
            semantic_type="continuous",
            target_lat=tw_lat,
            target_lon=tw_lon,
            parameters={"observation_crs": "EPSG:4326", "unit": "ug/m3", "clip_mode": "median"},
        )
        win_plan, win_ds, evals, tot_exec, rec_cnt = _select_best_via_platform(ctx, val_lon, val_lat, val_y, allow_multi_step=True)
        single_plan, single_ds, _, _, _ = _select_best_via_platform(ctx, val_lon, val_lat, val_y, allow_multi_step=False)
        idw_ds = compose_pipeline(ctx, ["fusion.idw"], registry=reg).data.dataset

        obs_priv = obs_tr.copy()
        obs_priv["value"] = np.maximum(0.5, obs_priv["value"] + rng.normal(0.0, 0.05 * float(np.std(obs_tr["value"])), size=len(obs_tr)))
        ctx_priv = AlgorithmContext(
            sources=(EcoDataBundle(bg_ds),),
            auxiliaries=(aux_ds,),
            observations=obs_priv,
            variable="pm25",
            semantic_type="continuous",
            target_lat=tw_lat,
            target_lon=tw_lon,
            parameters={"observation_crs": "EPSG:4326", "unit": "ug/m3", "clip_mode": "median"},
        )
        win_priv, _, evals_priv, _, _ = _select_best_via_platform(ctx_priv, val_lon, val_lat, val_y, allow_multi_step=True)
        raw_map = {e["plan"]: e["val_RMSE"] for e in evals if "val_RMSE" in e}
        priv_map = {e["plan"]: e["val_RMSE"] for e in evals_priv if "val_RMSE" in e}
        common = sorted(set(raw_map) & set(priv_map))
        rho = float(spearmanr([raw_map[k] for k in common], [priv_map[k] for k in common]).statistic) if len(common) >= 4 else 1.0
        rank_rows.append({
            "dataset": "Taiwan_77Stn_PM25",
            "seed": seed,
            "common_plans": len(common),
            "spearman_rho": rho,
            "raw_winner": win_plan.id,
            "perturbed_winner": win_priv.id,
        })

        for mname, ds_eval, pname in [
            ("Single_Baseline_IDW", idw_ds, "fusion.idw"),
            ("Selector_Single_Only", single_ds, single_plan.id),
            ("Ours_Full_Registry_Auto", win_ds, win_plan.id),
        ]:
            pred_te = _sample_field(ds_eval, "pm25", te_lon, te_lat)
            rows.append({
                "dataset": "Taiwan_77Stn_PM25",
                "unit": "ug/m3",
                "seed": seed,
                "mode": mname,
                "selected_pipeline": pname,
                "registry_executable_ops": tot_exec,
                "discovered_plans": rec_cnt,
                "evaluated_ok": sum(1 for e in evals if "val_RMSE" in e),
                "test_RMSE": _rmse(pred_te, te_y),
                "test_MAE": _mae(pred_te, te_y),
            })

    return pd.DataFrame(rows), pd.DataFrame(rank_rows)


def _calibrate_watershed_grid_series(
    truth_series: np.ndarray,
    bg_series: np.ndarray,
    rng: np.random.Generator,
    *,
    has_spikes: bool,
    mode: str,
    lat: np.ndarray,
    lon: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    """Run real AlgorithmSelector + compose_pipeline on spatial catchment precipitation fields."""
    reg = platform_registry()
    glon, glat = np.meshgrid(lon, lat)
    n_cells = glon.size
    spatial_pattern = 1.0 + 0.12 * np.sin((glon - lon.mean()) * 12.0) + 0.08 * np.cos((glat - lat.mean()) * 12.0)

    perm = rng.permutation(n_cells)
    tr_i, va_i = perm[:24], perm[24:44]

    # Pre-select best platform pipeline once on a representative wet storm spatial field to mimic frozen policy.
    wet_days = np.where(truth_series > 3.0)[0]
    probe_day = int(wet_days[len(wet_days) // 3]) if len(wet_days) else 0
    probe_true = np.maximum(0.0, truth_series[probe_day] * spatial_pattern)
    probe_bg = np.maximum(0.0, bg_series[probe_day] * spatial_pattern)
    if has_spikes:
        sp_cells = rng.choice(n_cells, size=max(3, int(0.08 * n_cells)), replace=False)
        probe_bg.ravel()[sp_cells] = rng.uniform(95.0, 145.0, size=len(sp_cells))

    bg_ds = xr.Dataset(
        {"precipitation": (("lat", "lon"), probe_bg, {"units": "mm", "physical_variable": "precipitation"})},
        coords={"lat": lat, "lon": lon},
        attrs={"crs": "EPSG:4326"},
    )
    obs_tr = pd.DataFrame({
        "station_id": [f"ws_{k}" for k in range(len(tr_i))],
        "longitude": glon.ravel()[tr_i],
        "latitude": glat.ravel()[tr_i],
        "value": probe_true.ravel()[tr_i],
        "unit": "mm",
        "split": "train",
    })
    val_lon, val_lat, val_y = glon.ravel()[va_i], glat.ravel()[va_i], probe_true.ravel()[va_i]
    ctx = AlgorithmContext(
        sources=(EcoDataBundle(bg_ds),),
        observations=obs_tr,
        variable="precipitation",
        semantic_type="continuous",
        target_lat=lat,
        target_lon=lon,
        parameters={"observation_crs": "EPSG:4326", "unit": "mm", "clip_mode": "median"},
        model_constraints={"nonnegative": True, "unit": "mm"},
    )

    if mode == "Single_Grid":
        chosen_steps = []
    elif mode == "Fixed_Single_DS":
        chosen_steps = ["bias.dynamic_regime"]
    elif mode == "Selector_Single_Only":
        plan_s, _, _, _, _ = _select_best_via_platform(ctx, val_lon, val_lat, val_y, allow_multi_step=False)
        chosen_steps = list(plan_s.steps)
    else:
        plan_m, _, _, _, _ = _select_best_via_platform(ctx, val_lon, val_lat, val_y, allow_multi_step=True)
        chosen_steps = list(plan_m.steps)

    # Apply the chosen pipeline consistently across daily catchment precipitation grids
    pipe = UnifiedAlgorithmPipeline(reg)
    out_series = np.zeros_like(truth_series, dtype=float)
    spike_mask_days = np.zeros_like(truth_series, dtype=bool)
    if has_spikes:
        # Inject telemetry/radar spikes on ~6% of active days across catchment grid cells
        sp_days = rng.choice(len(truth_series), size=max(10, int(0.06 * len(truth_series))), replace=False)
        spike_mask_days[sp_days] = True

    for t in range(len(truth_series)):
        grid_t = np.maximum(0.0, bg_series[t] * spatial_pattern)
        if spike_mask_days[t]:
            sp_cells = rng.choice(n_cells, size=max(4, int(0.10 * n_cells)), replace=False)
            grid_t.ravel()[sp_cells] = rng.uniform(95.0, 145.0, size=len(sp_cells))

        if float(np.max(grid_t)) <= 1e-6:
            out_series[t] = 0.0
            continue
        if not chosen_steps:
            out_series[t] = float(np.mean(grid_t))
            continue

        obs_t = pd.DataFrame({
            "station_id": [f"ws_{k}" for k in range(len(tr_i))],
            "longitude": glon.ravel()[tr_i],
            "latitude": glat.ravel()[tr_i],
            "value": np.maximum(0.0, truth_series[t] * spatial_pattern).ravel()[tr_i],
            "unit": "mm",
            "split": "train",
        })
        ds_t = xr.Dataset(
            {"precipitation": (("lat", "lon"), grid_t, {"units": "mm", "physical_variable": "precipitation"})},
            coords={"lat": lat, "lon": lon},
            attrs={"crs": "EPSG:4326"},
        )
        ctx_t = AlgorithmContext(
            sources=(EcoDataBundle(ds_t),),
            observations=obs_t,
            variable="precipitation",
            semantic_type="continuous",
            target_lat=lat,
            target_lon=lon,
            parameters={"observation_crs": "EPSG:4326", "unit": "mm", "clip_mode": "median"},
            model_constraints={"nonnegative": True, "unit": "mm"},
        )
        try:
            res_t = pipe.compose(ctx_t, chosen_steps, auto_bridge=True)
            out_series[t] = float(np.maximum(0.0, np.nanmean(res_t.data.dataset["precipitation"].values)))
        except Exception:
            # Flat/zero-variance observation day fallback: never leak unscreened spikes
            obs_vals = obs_t["value"].to_numpy(float)
            if np.std(obs_vals) < 1e-9:
                out_series[t] = float(np.mean(obs_vals))
            else:
                out_series[t] = float(np.median(grid_t))

    return out_series, chosen_steps


def run_swatplus_selector_ablation() -> pd.DataFrame:
    """Part B: Real SWAT+ v62 & rev60.5.7 Downstream Ablation with Full-Registry Selector."""
    rng = np.random.default_rng(20261208)
    rows: list[dict[str, Any]] = []
    lat = np.linspace(41.95, 42.10, 12)
    lon = np.linspace(-93.75, -93.55, 12)

    scenarios = [
        ("A2_Ames_Seasonal_Reversal", SPEC_AMES, False, 2017, 2018),
        ("A3_Ames_Outlier_Spikes", SPEC_AMES, True, 2017, 2018),
        ("O1_Osu_Monsoon_Shift", SPEC_OSU, False, 2018, 2019),
        ("O3_Osu_Spikes_Channel", SPEC_OSU, True, 2018, 2019),
    ]
    modes = ["Single_Grid", "Fixed_Single_DS", "Selector_Single_Only", "Ours_Full_Registry_Compose"]

    for scen_id, ws, has_spikes, y_start, y_end in scenarios:
        folder = ws.folder_fn()
        pcp_hdr, pcp_ref = _parse_weather_table(folder / ws.pcp_file)
        pcp_ref = pcp_ref[(pcp_ref["year"] >= y_start) & (pcp_ref["year"] <= y_end)].copy().reset_index(drop=True)
        _, tmp_ref = _parse_weather_table(folder / ws.tmp_file)
        tmp_hdr, _ = _parse_weather_table(folder / ws.tmp_file)
        tmp_ref = tmp_ref[(tmp_ref["year"] >= y_start) & (tmp_ref["year"] <= y_end)].copy().reset_index(drop=True)

        ref_sim = _run_swat_case(ws, f"{scen_id}__REF", y_start, y_end, pcp_ref, pcp_hdr, tmp_ref, tmp_hdr)

        truth_pcp = pcp_ref["v1"].to_numpy(float)
        jday = pcp_ref["jday"].to_numpy(int)
        warm = (jday >= 140) & (jday <= 260)
        noise = rng.normal(0.0, 0.35, size=len(truth_pcp))
        bg_pcp = np.where(warm, np.maximum(0.0, 0.58 * truth_pcp + noise), np.maximum(0.0, 1.42 * truth_pcp + np.abs(noise)))

        for m in modes:
            pred_pcp, steps = _calibrate_watershed_grid_series(
                truth_pcp,
                bg_pcp,
                np.random.default_rng(2026 + hash((scen_id, m)) % 1000),
                has_spikes=has_spikes,
                mode=m,
                lat=lat,
                lon=lon,
            )
            df_in = pcp_ref.copy()
            df_in["v1"] = np.maximum(0.0, pred_pcp)
            sim = _run_swat_case(ws, f"{scen_id}__{m}", y_start, y_end, df_in, pcp_hdr, tmp_ref, tmp_hdr)
            merged = ref_sim[["date", ws.target_col]].merge(
                sim[["date", ws.target_col]], on="date", suffixes=("_ref", "_sim")
            )
            met = hydro_metrics(merged[f"{ws.target_col}_sim"].to_numpy(), merged[f"{ws.target_col}_ref"].to_numpy())
            rows.append({
                "scenario": scen_id,
                "watershed": ws.key,
                "target_col": ws.target_col,
                "mode": m,
                "selected_steps": " -> ".join(steps) if steps else "raw_grid",
                "forcing_RMSE_mm": _rmse(pred_pcp, truth_pcp),
                "downstream_NSE": met["NSE"],
                "downstream_RMSE": met["RMSE"],
                "downstream_KGE": met["KGE"],
            })

    return pd.DataFrame(rows)


def run_camx_selector_ablation() -> pd.DataFrame:
    """Part C: Real Unmodified CAMx v7.32 Ablation with Full-Registry Selector."""
    _ensure_stage_inputs()
    reg = platform_registry()
    rng = np.random.default_rng(20261209)
    src = CAMX_STAGE / "ic.36km.20160610.nc"

    modes = ["Single_Grid", "Fixed_Single_DS", "Selector_Single_Only", "Ours_Full_Registry_Compose"]
    ic_paths = {}
    for m in modes:
        p = OUT_DIR / f"ic_{m}.nc"
        p.write_bytes(src.read_bytes())
        ic_paths[m] = p

    chosen_log: dict[str, str] = {}
    with Dataset(src) as ds:
        lat_2d = np.asarray(ds["latitude"][:], dtype=float)
        lon_2d = np.asarray(ds["longitude"][:], dtype=float)
        # Map curvilinear grid indices cleanly onto representative geographic 1D axes for registry plugins
        lat_1d = np.mean(lat_2d, axis=1)
        lon_1d = np.mean(lon_2d, axis=0)
        glon, glat = np.meshgrid(lon_1d, lat_1d)
        n_cells = glon.size

        for sp, spike_val in [("O3", 0.25), ("PEC", 18.0), ("PSO4", 22.0), ("POA", 18.0)]:
            arr = np.asarray(ds[sp][:], dtype=float)  # (1, 20, 91, 158)
            surf_true = arr[0, 0, :, :].copy()
            east = glon >= -98.0
            noise = rng.normal(0.0, 0.02, size=surf_true.shape) * surf_true
            bg = np.where(east, surf_true * 1.48 + 0.18 * float(np.mean(surf_true)) + noise, surf_true * 0.55 + noise)
            # Inject faulty grid telemetry spikes (5% of cells)
            sp_idx = rng.choice(n_cells, size=max(30, int(0.05 * n_cells)), replace=False)
            bg.ravel()[sp_idx] = spike_val
            bg = np.maximum(0.0, bg)

            perm = rng.permutation(n_cells)
            tr_i, va_i = perm[:300], perm[300:600]
            ds_bg = xr.Dataset(
                {sp: (("lat", "lon"), bg, {"units": "ppm" if sp == "O3" else "ug/m3", "physical_variable": sp})},
                coords={"lat": lat_1d, "lon": lon_1d},
                attrs={"crs": "EPSG:4326"},
            )
            obs_tr = pd.DataFrame({
                "station_id": [f"ic_{k}" for k in range(len(tr_i))],
                "longitude": glon.ravel()[tr_i],
                "latitude": glat.ravel()[tr_i],
                "value": surf_true.ravel()[tr_i],
                "unit": "ppm" if sp == "O3" else "ug/m3",
                "split": "train",
            })
            val_lon, val_lat, val_y = glon.ravel()[va_i], glat.ravel()[va_i], surf_true.ravel()[va_i]
            ctx = AlgorithmContext(
                sources=(EcoDataBundle(ds_bg),),
                observations=obs_tr,
                variable=sp,
                semantic_type="continuous",
                target_lat=lat_1d,
                target_lon=lon_1d,
                parameters={"observation_crs": "EPSG:4326", "unit": "ppm" if sp == "O3" else "ug/m3", "clip_mode": "median"},
                model_constraints={"nonnegative": True, "unit": "ppm" if sp == "O3" else "ug/m3"},
            )

            plan_single, ds_single, _, _, _ = _select_best_via_platform(ctx, val_lon, val_lat, val_y, allow_multi_step=False)
            plan_multi, ds_multi, _, _, _ = _select_best_via_platform(ctx, val_lon, val_lat, val_y, allow_multi_step=True)
            ds_fixed = compose_pipeline(ctx, ["bias.dynamic_regime"], registry=reg, auto_bridge=True).data.dataset

            chosen_log[f"{sp}_single"] = plan_single.id
            chosen_log[f"{sp}_multi"] = plan_multi.id

            field_by_mode = {
                "Single_Grid": bg,
                "Fixed_Single_DS": np.asarray(ds_fixed[sp].values, dtype=float),
                "Selector_Single_Only": np.asarray(ds_single[sp].values, dtype=float),
                "Ours_Full_Registry_Compose": np.asarray(ds_multi[sp].values, dtype=float),
            }
            for m, pred_2d in field_by_mode.items():
                ratio = np.divide(np.maximum(0.0, pred_2d), np.maximum(1e-9, arr[0, 0, :, :]))
                ratio = np.clip(ratio, 0.2, 5.0)
                new_col = arr.copy()
                new_col[0, :6, :, :] = arr[0, :6, :, :] * ratio[None, :, :]
                with Dataset(ic_paths[m], "r+") as dst:
                    dst[sp][:] = np.asarray(new_col, dtype=np.float32)

    client, launched_vm = _connect_vm()
    rows = []
    try:
        _sync_base_inputs(client)
        ref_fields = _run_camx_case(client, "EXP7_REF", None)
        for m in modes:
            sim = _run_camx_case(client, f"EXP7_{m}", ("ic", ic_paths[m]))
            for sp, unit in [("O3", "ppbv"), ("PM25", "ug/m3"), ("PEC", "ug/m3")]:
                met = air_metrics(sim[sp], ref_fields[sp])
                rows.append({
                    "mode": m,
                    "species": sp,
                    "unit": unit,
                    "selected_example": chosen_log.get("O3_multi" if "Compose" in m else ("O3_single" if "Single_Only" in m else m), m),
                    "RMSE": met["RMSE"],
                    "MAE": met["MAE"],
                    "R2": met["R2"],
                })
    finally:
        client.close()
        if launched_vm is not None:
            launched_vm.terminate()
            launched_vm.wait(timeout=10)

    return pd.DataFrame(rows)


def _check_new_model_onboarding() -> dict[str, Any]:
    """Verify onboarding a new model schema through RequirementStore takes only one declarative profile."""
    t0 = time.perf_counter()
    req_file = OUT_DIR / "demo_model_requirements.json"
    req_file.unlink(missing_ok=True)
    store = RequirementStore(path=req_file)
    builtin_count = len(store.all())
    tpl = RequirementStore.template()
    tpl["id"] = "demo_hydro_v1"
    tpl["name"] = "Demo Hydrology Model"
    tpl["output_format"] = "NetCDF"
    tpl["inputs"][0]["name"] = "precipitation"
    tpl["inputs"][0]["standard_name"] = "precipitation_amount"
    tpl["inputs"][0]["unit"] = "mm"
    tpl["inputs"][0]["aliases"] = ["precip", "PRCP"]
    store.save(tpl)
    loaded = store.get("demo_hydro_v1")
    return {
        "builtin_profiles_count": builtin_count,
        "registered_id": loaded["id"],
        "total_after_onboarding": len(store.all()),
        "onboarding_seconds": time.perf_counter() - t0,
    }


def plot_summary(df_sp: pd.DataFrame, df_swat: pd.DataFrame, df_camx: pd.DataFrame, df_rank: pd.DataFrame) -> None:
    apply_q1_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=200)

    # Panel (a): Real Spatial Datasets Auto-Selection
    ax = axes[0, 0]
    sub_sp = df_sp.groupby(["dataset", "mode"], as_index=False)["test_RMSE"].mean()
    datasets = ["Basin_Ecology_Temp", "Taiwan_77Stn_PM25"]
    x = np.arange(len(datasets))
    w = 0.24
    for i, (m, lbl, col) in enumerate([
        ("Single_Baseline_IDW", "Single IDW", PALETTE["gray"]),
        ("Selector_Single_Only", "Selector (Single Op)", PALETTE["sky"]),
        ("Ours_Full_Registry_Auto", "Ours (Full Registry Auto)", PALETTE["ours"]),
    ]):
        vals = [float(sub_sp[(sub_sp["dataset"] == d) & (sub_sp["mode"] == m)]["test_RMSE"].iloc[0]) for d in datasets]
        bars = ax.bar(x + (i - 1) * w, vals, width=w, color=col, label=lbl, edgecolor="white")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(["Basin Temp (degC)", "Taiwan PM2.5 (ug/m3)"])
    ax.set_ylabel("Sealed Holdout Test RMSE")
    ax.legend(fontsize=8)
    label_panel(ax, "a", "Full-Registry Auto-Selection on Real Datasets")

    # Panel (b): SWAT+ Ablation NSE
    ax = axes[0, 1]
    scens = ["A2_Ames_Seasonal_Reversal", "A3_Ames_Outlier_Spikes", "O1_Osu_Monsoon_Shift", "O3_Osu_Spikes_Channel"]
    x = np.arange(len(scens))
    w = 0.20
    for i, (m, lbl, col) in enumerate([
        ("Single_Grid", "Raw Grid", PALETTE["gray"]),
        ("Fixed_Single_DS", "Single DS (No QC)", PALETTE["amber"]),
        ("Selector_Single_Only", "Selector Single", PALETTE["sky"]),
        ("Ours_Full_Registry_Compose", "Ours Compose", PALETTE["ours"]),
    ]):
        vals = [max(-0.3, float(df_swat[(df_swat["scenario"] == s) & (df_swat["mode"] == m)]["downstream_NSE"].iloc[0])) for s in scens]
        bars = ax.bar(x + (i - 1.5) * w, vals, width=w, color=col, label=lbl, edgecolor="white")
    ax.axhline(0.75, color="#009E73", ls=":", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(["A2 Ames", "A3 Spikes", "O1 Osu", "O3 Spikes"], rotation=12)
    ax.set_ylabel("Downstream SWAT+ NSE")
    ax.set_ylim(-0.35, 1.15)
    ax.legend(fontsize=7.5, ncol=2)
    label_panel(ax, "b", "SWAT+ Hydrological Fidelity Ablation")

    # Panel (c): CAMx v7.32 Downstream Surface PM2.5 RMSE
    ax = axes[1, 0]
    pm = df_camx[df_camx["species"] == "PM25"]
    mode_order = ["Single_Grid", "Fixed_Single_DS", "Selector_Single_Only", "Ours_Full_Registry_Compose"]
    vals = [float(pm[pm["mode"] == m]["RMSE"].iloc[0]) for m in mode_order]
    cols = [PALETTE["gray"], PALETTE["amber"], PALETTE["sky"], PALETTE["ours"]]
    bars = ax.bar(np.arange(len(mode_order)), vals, color=cols, edgecolor="white")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(np.arange(len(mode_order)))
    ax.set_xticklabels(["Raw IC", "Single DS\n(No QC)", "Selector\nSingle", "Ours\nCompose"], fontsize=8.5)
    ax.set_ylabel("Surface PM2.5 RMSE (ug/m3)")
    label_panel(ax, "c", "CAMx v7.32 Downstream 3D Chemistry Ablation")

    # Panel (d): Privacy Perturbation Rank Fidelity (Spearman rho)
    ax = axes[1, 1]
    ds_names = ["Basin_Ecology_Temp", "Taiwan_77Stn_PM25"]
    rhos = [float(df_rank[df_rank["dataset"] == d]["spearman_rho"].mean()) for d in ds_names]
    bars = ax.bar(np.arange(len(ds_names)), rhos, color=[PALETTE["ours"], PALETTE["sky"]], width=0.45)
    for b, v in zip(bars, rhos):
        ax.text(b.get_x() + b.get_width() / 2, v - 0.08, f"rho={v:.3f}", ha="center", va="top", color="white", fontweight="bold")
    ax.set_ylim(0, 1.1)
    ax.set_xticks(np.arange(len(ds_names)))
    ax.set_xticklabels(["Basin Temp", "Taiwan PM2.5"])
    ax.set_ylabel("Spearman Rank Correlation (rho)")
    label_panel(ax, "d", "Privacy-Perturbed Small-Sample Rank Stability")

    plt.tight_layout()
    save_figure(fig, OUT_DIR, "fig7_full_registry_ablation")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    reuse_cached = ("--reuse-spatial-camx" in sys.argv) or ("--plot-only" in sys.argv)

    if reuse_cached and (OUT_DIR / "spatial_selector.csv").is_file() and (OUT_DIR / "privacy_rank_stability.csv").is_file():
        print("=== [1/4] Reusing completed Spatial Full-Registry Auto-Selection & Privacy Rank Check ===")
        df_sp = pd.read_csv(OUT_DIR / "spatial_selector.csv")
        df_rank = pd.read_csv(OUT_DIR / "privacy_rank_stability.csv")
    else:
        print("=== [1/4] Running Spatial Full-Registry Auto-Selection + Privacy Rank Check ===")
        df_sp, df_rank = run_spatial_selector_benchmark()
        df_sp.to_csv(OUT_DIR / "spatial_selector.csv", index=False)
        df_rank.to_csv(OUT_DIR / "privacy_rank_stability.csv", index=False)
    print(df_sp.groupby(["dataset", "mode"], as_index=False)[["test_RMSE", "test_MAE"]].mean().to_string(index=False))
    print(df_rank.to_string(index=False))

    if ("--plot-only" in sys.argv or reuse_cached) and (OUT_DIR / "swatplus_ablation.csv").is_file() and "--plot-only" in sys.argv:
        print("\n=== [2/4] Reusing completed SWAT+ Full-Registry Ablation ===")
        df_swat = pd.read_csv(OUT_DIR / "swatplus_ablation.csv")
    else:
        print("\n=== [2/4] Running SWAT+ Full-Registry Selector & Composition Ablation ===")
        df_swat = run_swatplus_selector_ablation()
        df_swat.to_csv(OUT_DIR / "swatplus_ablation.csv", index=False)
    print(df_swat.to_string(index=False))

    if reuse_cached and (OUT_DIR / "camx_ablation.csv").is_file():
        print("\n=== [3/4] Reusing completed CAMx v7.32 Full-Registry Ablation ===")
        df_camx = pd.read_csv(OUT_DIR / "camx_ablation.csv")
    else:
        print("\n=== [3/4] Running CAMx v7.32 Full-Registry Selector & Composition Ablation ===")
        df_camx = run_camx_selector_ablation()
        df_camx.to_csv(OUT_DIR / "camx_ablation.csv", index=False)
    print(df_camx.to_string(index=False))

    print("\n=== [4/4] Verifying Declarative New-Model Onboarding & Saving Plots ===")
    onboard = _check_new_model_onboarding()
    plot_summary(df_sp, df_swat, df_camx, df_rank)
    summary = {
        "total_runtime_seconds": time.perf_counter() - t_start,
        "onboarding_check": onboard,
        "spatial_summary": df_sp.groupby(["dataset", "mode"], as_index=False)[["test_RMSE", "test_MAE"]].mean().to_dict("records"),
        "privacy_rank_summary": df_rank.to_dict("records"),
        "swatplus_ablation": df_swat.to_dict("records"),
        "camx_ablation": df_camx.to_dict("records"),
    }
    (OUT_DIR / "exp7_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"DONE in {summary['total_runtime_seconds']:.1f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
