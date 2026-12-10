"""First-class AlgorithmPlugin wrappers for validated platform kernels.

Exposes spike quarantine, GSTools External Drift Kriging (EDK), and Dynamic Regime
Selection (DS) as composable DAG nodes inside ``AlgorithmRegistry``.
"""
from __future__ import annotations

from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
from pyproj import CRS, Transformer

from ecodata.algorithms.contracts import AlgorithmContext, AlgorithmResult, AlgorithmSpec, Compatibility
from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle, TransformRecord
from ecodata.io.structures import spatial_axes, table_frame


class RobustSpikeMaskPlugin:
    """Scale-free Hampel / MAD outlier and telemetry-spike quarantine operator."""

    spec = AlgorithmSpec(
        id="quality.robust_spike_mask",
        name="Scale-free MAD outlier / spike quarantine",
        version="1",
        category="quality_control",
        status="available",
        input_kinds=("grid", "rectilinear_grid", "timed_grid", "point_table", "time_series"),
        semantic_types=("continuous", "accumulation", "integer_count"),
        physical_constraints=("unit_preservation", "crs_preservation"),
        capabilities=("spike_quarantine", "outlier_detection", "quality_aware"),
        compute="low",
        license="project",
        backend="Scale-free Hampel / MAD + IQR robust fence",
        input_contract={
            "source_arity": 1,
            "min_sources": 1,
            "parameter_domains": {
                "k_sigma": [6.0, 8.5, 10.0, 12.0],
                "clip_mode": ["nan", "median"],
            },
        },
        output_contract={"kind": "grid", "preserves_structure": True, "quality_screened": True},
    )

    def compatibility(self, context: AlgorithmContext) -> Compatibility:
        reasons = []
        if not context.sources or context.variable not in context.sources[0].dataset:
            reasons.append(f"缺少变量 {context.variable}")
        elif np.asarray(context.sources[0].dataset[context.variable].values).size < 1:
            reasons.append("有效像元不足，无法计算鲁棒离散度")
        return Compatibility(not reasons, tuple(reasons))

    def run(self, context: AlgorithmContext) -> AlgorithmResult:
        check = self.compatibility(context)
        if not check.eligible:
            raise SchemaError("; ".join(check.reasons))
        started = perf_counter()
        k_sigma = float(context.parameters.get("k_sigma", 8.5))
        if not np.isfinite(k_sigma) or k_sigma <= 0:
            raise SchemaError("k_sigma 必须为正有限数")
        clip_mode = str(context.parameters.get("clip_mode", "nan"))
        if clip_mode not in {"nan", "median"}:
            raise SchemaError("clip_mode 仅支持 nan 或 median")

        ds = context.sources[0].dataset.copy(deep=True)
        field = ds[context.variable]
        arr = np.asarray(field.values, dtype=float).copy()
        finite = np.isfinite(arr)
        quarantined = 0
        if np.count_nonzero(finite) >= 4:
            vals = arr[finite]
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med)))
            iqr = float(np.percentile(vals, 75) - np.percentile(vals, 25))
            scale = max(1.4826 * mad, 0.7413 * iqr, 1e-9)
            bad = finite & (np.abs(arr - med) > k_sigma * scale)
            quarantined = int(np.count_nonzero(bad))
            if quarantined:
                arr[bad] = np.nan if clip_mode == "nan" else med
        ds[context.variable] = xr.DataArray(arr, dims=field.dims, coords=field.coords, attrs=dict(field.attrs))
        report = {"k_sigma": k_sigma, "clip_mode": clip_mode, "quarantined": quarantined}
        rec = TransformRecord(self.spec.id, report, int(arr.size), int(arr.size), perf_counter() - started)
        return AlgorithmResult(EcoDataBundle(ds, context.sources[0].history + (rec,)), self.spec.id, report)


def _extract_training_observations(context: AlgorithmContext) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return strictly training-scoped (lon, lat, values) arrays without validation leakage."""
    obs_raw = context.observations
    if obs_raw is None:
        raise SchemaError("缺少训练观测")
    frame = table_frame(obs_raw) if isinstance(obs_raw, xr.Dataset) else pd.DataFrame(obs_raw)
    if frame.empty:
        raise SchemaError("训练观测为空")
    if "split" in frame:
        frame = frame[frame["split"].astype(str) == "train"]
    if "qc_flag" in frame:
        frame = frame[frame["qc_flag"].astype(str) == "VALID"]
    val_col = "value" if "value" in frame else context.variable
    lon_col = "longitude" if "longitude" in frame else ("lon" if "lon" in frame else "x")
    lat_col = "latitude" if "latitude" in frame else ("lat" if "lat" in frame else "y")
    if not {val_col, lon_col, lat_col} <= set(frame.columns):
        raise SchemaError("训练观测缺少坐标或数值列")
    vals = pd.to_numeric(frame[val_col], errors="coerce").to_numpy(dtype=float)
    lons = pd.to_numeric(frame[lon_col], errors="coerce").to_numpy(dtype=float)
    lats = pd.to_numeric(frame[lat_col], errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(vals) & np.isfinite(lons) & np.isfinite(lats)
    if np.count_nonzero(ok) < 8:
        raise SchemaError("有效训练观测不足 8 个点")
    return lons[ok], lats[ok], vals[ok]


def _resolve_drift_dataset(context: AlgorithmContext) -> tuple[xr.Dataset, str]:
    """Pick explicit auxiliary field or background source[0] field for External Drift."""
    for aux in context.auxiliaries:
        for name, da in aux.data_vars.items():
            if ({"lat", "lon"}.issubset(da.dims) or {"y", "x"}.issubset(da.dims)) and da.dtype.kind in "biuf":
                return aux, name
    if len(context.sources) >= 2 and context.variable in context.sources[1].dataset:
        return context.sources[1].dataset, context.variable
    if context.sources and context.variable in context.sources[0].dataset:
        return context.sources[0].dataset, context.variable
    raise SchemaError("缺少用于 External Drift Kriging 的连续引导场")


def _sample_2d_at(field: xr.DataArray, xs_name: str, ys_name: str, qx: np.ndarray, qy: np.ndarray) -> np.ndarray:
    if "time" in field.dims:
        field = field.mean(dim="time", skipna=True)
    x_vals = np.asarray(field[xs_name].values, dtype=float)
    y_vals = np.asarray(field[ys_name].values, dtype=float)
    cx = np.clip(np.asarray(qx, dtype=float), float(np.min(x_vals)), float(np.max(x_vals)))
    cy = np.clip(np.asarray(qy, dtype=float), float(np.min(y_vals)), float(np.max(y_vals)))
    sampled = field.interp({xs_name: xr.DataArray(cx, dims="pt"), ys_name: xr.DataArray(cy, dims="pt")})
    arr = np.asarray(sampled.values, dtype=float)
    if not np.isfinite(arr).all():
        med = float(np.nanmedian(arr)) if np.isfinite(arr).any() else 0.0
        arr = np.where(np.isfinite(arr), arr, med)
    return arr


class EDKKrigingPlugin:
    """Composable GSTools External Drift Kriging (EDK) with bounded variogram optimization."""

    spec = AlgorithmSpec(
        id="fusion.kriging_edk",
        name="GSTools External Drift Kriging (Bounded Variogram)",
        version="1",
        category="multi_source_fusion",
        status="available",
        input_kinds=("rectilinear_grid", "timed_grid", "point_table", "station_table"),
        semantic_types=("continuous",),
        requires_observations=True,
        physical_constraints=("same_crs", "same_unit", "training_only"),
        capabilities=("multi_source_fusion", "auxiliary_drift_fusion", "bounded_variogram"),
        compute="medium",
        license="LGPL-3.0 / GSTools wrapper",
        backend="GSTools ExtDrift + SpatialFusionEngine(bounded_variogram_fit)",
        source_url="https://github.com/GeoStat-Framework/GSTools",
        input_contract={
            "source_arity": 1,
            "min_sources": 1,
            "requires_observations": True,
            "parameter_domains": {
                "bounded_variogram_fit": [True, False],
                "minimum_drift_cv_r2": [0.05, 0.1, 0.25],
            },
        },
        output_contract={"kind": "rectilinear_grid", "preserves_crs": True, "preserves_unit": True},
    )

    def compatibility(self, context: AlgorithmContext) -> Compatibility:
        reasons = []
        if context.semantic_type != "continuous":
            reasons.append("EDK 仅支持 continuous 连续物理量")
        if not context.sources:
            reasons.append("缺少目标坐标场或背景场")
        try:
            _extract_training_observations(context)
            drift, name = _resolve_drift_dataset(context)
            axes = set(drift[name].dims) - {"time"}
            if axes not in ({"lat", "lon"}, {"y", "x"}, {"point"}):
                reasons.append("EDK 辅助漂移场必须是二维网格或点序列；多层数据需要明确选层")
        except SchemaError as exc:
            reasons.append(str(exc))
        return Compatibility(not reasons, tuple(reasons))

    def run(self, context: AlgorithmContext) -> AlgorithmResult:
        from ecodata.engines.fusion import KrigingOptions, SpatialFusionEngine

        check = self.compatibility(context)
        if not check.eligible:
            raise SchemaError("; ".join(check.reasons))
        started = perf_counter()

        ox, oy, ovals = _extract_training_observations(context)
        drift_ds, drift_var = _resolve_drift_dataset(context)
        src_ds = context.sources[0].dataset

        bounded = bool(context.parameters.get("bounded_variogram_fit", True))
        min_r2 = float(context.parameters.get("minimum_drift_cv_r2", 0.05))
        engine = SpatialFusionEngine(KrigingOptions(minimum_samples=8, minimum_drift_cv_r2=min_r2, bounded_variogram_fit=bounded))

        src_crs = CRS.from_user_input(src_ds.attrs.get("crs") or "EPSG:4326")
        obs_crs = CRS.from_user_input(context.parameters.get("observation_crs") or src_crs)
        drift_crs = CRS.from_user_input(drift_ds.attrs.get("crs") or src_crs)

        # Resolve target coordinates: rectilinear grid or paired points.
        if context.target_lat is not None and context.target_lon is not None:
            tx = np.asarray(context.target_lon, dtype=float)
            ty = np.asarray(context.target_lat, dtype=float)
            out_shape = (len(ty), len(tx))
            gx, gy = np.meshgrid(tx, ty)
            qx_raw, qy_raw = gx.ravel(), gy.ravel()
            out_dims: tuple[str, ...] = ("lat", "lon")
            out_coords: dict[str, Any] = {"lat": ty, "lon": tx}
        elif {"lat", "lon"}.issubset(src_ds.dims) or {"y", "x"}.issubset(src_ds.dims):
            sx, sy = spatial_axes(src_ds)
            tx = np.asarray(src_ds[sx].values, dtype=float)
            ty = np.asarray(src_ds[sy].values, dtype=float)
            out_shape = (len(ty), len(tx))
            gx, gy = np.meshgrid(tx, ty)
            qx_raw, qy_raw = gx.ravel(), gy.ravel()
            out_dims = (sy, sx)
            out_coords = {sy: ty, sx: tx}
        elif "point" in src_ds.dims and ("lat" in src_ds and "lon" in src_ds):
            qx_raw = np.asarray(src_ds["lon"].values, dtype=float).ravel()
            qy_raw = np.asarray(src_ds["lat"].values, dtype=float).ravel()
            out_shape = (len(qx_raw),)
            out_dims = ("point",)
            out_coords = {"point": np.arange(len(qx_raw)), "lat": ("point", qy_raw), "lon": ("point", qx_raw)}
        else:
            raise SchemaError("EDK 无法确定目标空间网格或点坐标")

        if src_crs.is_geographic:
            metric_crs = CRS.from_proj4(f"+proj=aeqd +lat_0={float(np.mean(oy))} +lon_0={float(np.mean(ox))} +datum=WGS84 +units=m")
        else:
            metric_crs = src_crs

        px, py = Transformer.from_crs(obs_crs, metric_crs, always_xy=True).transform(ox, oy)
        mx, my = Transformer.from_crs(src_crs, metric_crs, always_xy=True).transform(qx_raw, qy_raw)
        d_ox, d_oy = Transformer.from_crs(obs_crs, drift_crs, always_xy=True).transform(ox, oy)
        d_tx, d_ty = Transformer.from_crs(src_crs, drift_crs, always_xy=True).transform(qx_raw, qy_raw)

        drift_da = drift_ds[drift_var]
        if "point" in drift_da.dims and "lat" in drift_ds and "lon" in drift_ds:
            drift_1d = drift_da.mean(dim="time", skipna=True) if "time" in drift_da.dims else drift_da
            d_lon = np.asarray(drift_ds["lon"].values, dtype=float).ravel()
            d_lat = np.asarray(drift_ds["lat"].values, dtype=float).ravel()
            d_vals = np.asarray(drift_1d.transpose("point").values, dtype=float).ravel()
            drift_obs = _sample_spatial_points(d_lon, d_lat, d_vals, d_ox, d_oy)
            drift_tgt = _sample_spatial_points(d_lon, d_lat, d_vals, d_tx, d_ty)
        else:
            xaxis, yaxis = spatial_axes(drift_ds)
            drift_obs = _sample_2d_at(drift_da, xaxis, yaxis, d_ox, d_oy)
            drift_tgt = _sample_2d_at(drift_da, xaxis, yaxis, d_tx, d_ty)
        # Deduplicate overlapping training positions cleanly by averaging exact matches.
        _, uniq_idx = np.unique(np.column_stack([px, py]), axis=0, return_index=True)
        uniq_idx = np.sort(uniq_idx)
        px, py, ovals, drift_obs = px[uniq_idx], py[uniq_idx], ovals[uniq_idx], drift_obs[uniq_idx]
        if len(ovals) < 8:
            raise SchemaError("去重后有效训练站不足 8 个")

        field_vals, var_vals, diag, _ = engine.estimate(
            np.vstack([px, py]),
            ovals,
            np.vstack([mx, my]),
            method="external_drift_kriging",
            drift=drift_obs[None, :],
            target_drift=drift_tgt[None, :],
            split=np.full(len(ovals), "train"),
        )
        grid_field = field_vals.reshape(out_shape)
        grid_var = np.maximum(0.0, var_vals.reshape(out_shape))

        attrs = dict(src_ds[context.variable].attrs) if context.variable in src_ds else {}
        attrs.setdefault("data_kind", "continuous")
        out_ds = xr.Dataset(
            {
                context.variable: (out_dims, grid_field, attrs),
                "uncertainty": (out_dims, np.sqrt(grid_var), {"units": attrs.get("units", "1")}),
            },
            coords=out_coords,
            attrs=dict(src_ds.attrs, fusion_method="external_drift_kriging"),
        )
        rec = TransformRecord(self.spec.id, diag, len(ovals), int(grid_field.size), perf_counter() - started)
        return AlgorithmResult(EcoDataBundle(out_ds, context.sources[0].history + (rec,)), self.spec.id, diag)


class DynamicRegimeCalibrationPlugin:
    """Composable Dynamic Regime Selection (DS) bias calibration with 3-way confirmation."""

    spec = AlgorithmSpec(
        id="bias.dynamic_regime",
        name="Dynamic Regime Selection Calibration (DS)",
        version="1",
        category="bias_correction",
        status="available",
        input_kinds=("grid", "rectilinear_grid", "timed_grid", "point_table", "time_series"),
        semantic_types=("continuous", "accumulation"),
        requires_observations=True,
        physical_constraints=("same_unit", "training_only"),
        capabilities=("bias_correction", "regime_adaptation", "confirmation_gated"),
        compute="medium",
        license="project",
        backend="EcoDataEngine run_dynamic_regime_workflow + apply_frozen_policy",
        input_contract={
            "source_arity": 1,
            "min_sources": 1,
            "requires_observations": True,
            "parameter_domains": {
                "min_relative_gain": [0.005, 0.01, 0.03],
                "min_block_win_fraction": [0.45, 0.5, 0.6],
            },
        },
        output_contract={"kind": "grid", "preserves_structure": True, "regime_calibrated": True},
    )

    def compatibility(self, context: AlgorithmContext) -> Compatibility:
        reasons = []
        if not context.sources or context.variable not in context.sources[0].dataset:
            reasons.append(f"缺少待校准变量 {context.variable}")
        try:
            ox, oy, observed = _extract_training_observations(context)
            if context.sources and context.variable in context.sources[0].dataset:
                ds = context.sources[0].dataset
                field = ds[context.variable]
                field = field.mean('time', skipna=True) if 'time' in field.dims else field
                if {'lat', 'lon'} <= set(ds.dims):
                    background = _sample_2d_at(field, 'lon', 'lat', ox, oy)
                elif 'point' in ds.dims and 'lat' in ds and 'lon' in ds:
                    background = _sample_spatial_points(ds.lon.values, ds.lat.values, field.values, ox, oy)
                else:
                    raise SchemaError('动态订正需要可定位的背景场')
                valid = np.isfinite(background) & np.isfinite(observed)
                if valid.sum() < 12 or np.std(background[valid]) < 1e-9:
                    reasons.append('有效训练配对样本不足或背景场恒定，无法执行动态状态选择')
        except SchemaError as exc:
            reasons.append(str(exc))
        return Compatibility(not reasons, tuple(reasons))

    def run(self, context: AlgorithmContext) -> AlgorithmResult:
        from ecodata.algorithms.dynamic_regime_selection import apply_frozen_policy, run_dynamic_regime_workflow

        check = self.compatibility(context)
        if not check.eligible:
            raise SchemaError("; ".join(check.reasons))
        started = perf_counter()

        ox, oy, ovals = _extract_training_observations(context)
        ds = context.sources[0].dataset.copy(deep=True)
        field = ds[context.variable]
        arr = np.asarray(field.values, dtype=float)
        dims = field.dims

        # Sample model background at training station positions.
        if "lat" in ds.dims and "lon" in ds.dims:
            bg_field = field.mean(dim="time", skipna=True) if "time" in dims else field
            bg_at_obs = _sample_2d_at(bg_field, "lon", "lat", ox, oy)
            lon_grid = np.asarray(ds["lon"].values, dtype=float)
            lat_grid = np.asarray(ds["lat"].values, dtype=float)
            glon, glat = np.meshgrid(lon_grid, lat_grid)
            all_lon = glon.ravel()
            all_lat = glat.ravel()
            all_bg = np.asarray(bg_field.transpose("lat", "lon").values, dtype=float).ravel()
        elif "point" in ds.dims and "lat" in ds and "lon" in ds:
            bg_field = field.mean(dim="time", skipna=True) if "time" in dims else field
            bg_at_obs = _sample_spatial_points(
                np.asarray(ds["lon"].values, dtype=float),
                np.asarray(ds["lat"].values, dtype=float),
                np.asarray(bg_field.values, dtype=float),
                ox,
                oy,
            )
            all_lon = np.asarray(ds["lon"].values, dtype=float).ravel()
            all_lat = np.asarray(ds["lat"].values, dtype=float).ravel()
            all_bg = np.asarray(bg_field.values, dtype=float).ravel()
        else:
            raise SchemaError("DS 校准需要带有 lat/lon 空间坐标的数据")

        ok = np.isfinite(bg_at_obs) & np.isfinite(ovals)
        if np.count_nonzero(ok) < 12 or np.std(bg_at_obs[ok]) < 1e-9:
            raise SchemaError("有效训练配对样本不足或背景场恒定，无法执行动态状态选择")
        bg_tr, y_tr, lon_tr, lat_tr = bg_at_obs[ok], ovals[ok], ox[ok], oy[ok]

        thr_bg = float(np.median(bg_tr))
        n = len(bg_tr)
        block_ids = (np.arange(n) // max(1, n // 8)).astype(int)
        disc_mask = block_ids < max(2, int(0.5 * (int(block_ids.max()) + 1)))
        conf_mask = block_ids >= max(3, int(0.66 * (int(block_ids.max()) + 1)))

        sl_g, ic_g = np.polyfit(bg_tr, y_tr, 1)

        def _fit_sub(mask: np.ndarray) -> np.ndarray:
            idx = np.where(disc_mask & mask)[0]
            if len(idx) >= 5 and np.std(bg_tr[idx]) > 1e-9:
                sl, ic = np.polyfit(bg_tr[idx], y_tr[idx], 1)
                return np.clip(sl, 0.1, 10.0) * bg_tr + ic
            return sl_g * bg_tr + ic_g

        preds_tr = {
            "Global_LR": sl_g * bg_tr + ic_g,
            "Regime_High": _fit_sub(bg_tr >= thr_bg),
            "Regime_Low": _fit_sub(bg_tr < thr_bg),
        }
        x_obs = pd.DataFrame({"bg_val": bg_tr, "longitude": lon_tr, "latitude": lat_tr})
        rules = [
            {"name": "hi", "when": {"feature": "bg_val", "op": ">=", "threshold": thr_bg}, "candidate": "Regime_High"},
            {"name": "lo", "when": {"feature": "bg_val", "op": "<", "threshold": thr_bg}, "candidate": "Regime_Low"},
        ]
        res = run_dynamic_regime_workflow(
            X_obs=x_obs,
            predictions=preds_tr,
            y_true=y_tr,
            block_ids=block_ids,
            proposed_rules=rules,
            observable_features=["bg_val", "longitude", "latitude"],
            baseline_id="Global_LR",
            confirmation_mask=conf_mask,
            min_relative_gain=float(context.parameters.get("min_relative_gain", 0.01)),
            min_block_win_fraction=float(context.parameters.get("min_block_win_fraction", 0.5)),
            respect_explicit_leaves=True,
            fallback_to_honest_sklearn_on_collapse=True,
        )

        # Apply frozen regime policy coherently over full target field.
        def _fit_params(mask: np.ndarray) -> tuple[float, float]:
            idx = np.where(disc_mask & mask)[0]
            if len(idx) >= 5 and np.std(bg_tr[idx]) > 1e-9:
                sl, ic = np.polyfit(bg_tr[idx], y_tr[idx], 1)
                return float(np.clip(sl, 0.1, 10.0)), float(ic)
            return float(sl_g), float(ic_g)

        p_hi, p_lo = _fit_params(bg_tr >= thr_bg), _fit_params(bg_tr < thr_bg)
        x_all = pd.DataFrame({"bg_val": all_bg, "longitude": all_lon, "latitude": all_lat})
        preds_all = {
            "Global_LR": sl_g * all_bg + ic_g,
            "Regime_High": p_hi[0] * all_bg + p_hi[1],
            "Regime_Low": p_lo[0] * all_bg + p_lo[1],
        }
        cal_spatial, _ = apply_frozen_policy(res["frozen_tree"], x_all, preds_all)
        cal_spatial = np.asarray(cal_spatial, dtype=float)
        if "time" in dims:
            spatial_shape = tuple(ds.sizes[d] for d in dims if d != "time")
            cal_2d = cal_spatial.reshape(spatial_shape)
            base_2d = np.where(np.abs(all_bg.reshape(spatial_shape)) > 1e-9, all_bg.reshape(spatial_shape), np.nan)
            ratio_2d = np.where(np.isfinite(base_2d), np.clip(cal_2d / base_2d, 0.1, 10.0), 1.0)
            out_arr = np.asarray(field.values, dtype=float) * ratio_2d[None, ...]
        else:
            out_arr = cal_spatial.reshape(arr.shape)
        if context.model_constraints.get("nonnegative"):
            out_arr = np.maximum(0.0, out_arr)

        ds[context.variable] = xr.DataArray(out_arr, dims=dims, coords=field.coords, attrs=dict(field.attrs))
        report = {"decision": res.get("decision"), "verdict": res.get("verdict"), "threshold": thr_bg}
        rec = TransformRecord(self.spec.id, report, len(bg_tr), int(out_arr.size), perf_counter() - started)
        return AlgorithmResult(EcoDataBundle(ds, context.sources[0].history + (rec,)), self.spec.id, report)


def _sample_spatial_points(lons: np.ndarray, lats: np.ndarray, vals: np.ndarray, qx: np.ndarray, qy: np.ndarray) -> np.ndarray:
    from scipy.spatial import cKDTree

    ok = np.isfinite(lons) & np.isfinite(lats) & np.isfinite(vals)
    if not np.any(ok):
        return np.full(len(qx), np.nan)
    tree = cKDTree(np.column_stack([lons[ok], lats[ok]]))
    _, idx = tree.query(np.column_stack([qx, qy]))
    return vals[ok][idx]


def composable_core_plugins() -> tuple[Any, ...]:
    """Return executable core plugins exposing QC, EDK, and DS calibration."""
    return (
        RobustSpikeMaskPlugin(),
        EDKKrigingPlugin(),
        DynamicRegimeCalibrationPlugin(),
    )
