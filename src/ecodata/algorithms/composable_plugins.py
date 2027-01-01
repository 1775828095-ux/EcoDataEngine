"""First-class AlgorithmPlugin wrappers for validated platform kernels.

Exposes spike quarantine, GSTools External Drift Kriging (EDK), and Dynamic Regime
Selection (DS) as composable DAG nodes inside ``AlgorithmRegistry``.
"""
from __future__ import annotations

from dataclasses import replace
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
        elif context.variable=="galileo_embedding" and (
                context.sources[0].dataset.attrs.get("algorithm")=="features.galileo_nano"
                or context.sources[0].dataset[context.variable].attrs.get("source_role")=="learned_feature"
                or (context.sources[0].history and context.sources[0].history[-1].method=="features.galileo_nano")):
            reasons.append("Physical MAD spike screening cannot replace learned Nano feature components; use a validated feature-space detector")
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
        # Bind output-error evidence to the actual normalized parameters used
        # by this kernel, including defaults, not the model/sidecar description.
        from hashlib import sha256
        import json

        recipe = dict(algorithm=self.spec.id, version=self.spec.version, k_sigma=k_sigma, clip_mode=clip_mode)
        fingerprint = sha256(json.dumps(recipe, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        report = {"k_sigma": k_sigma, "clip_mode": clip_mode, "quarantined": quarantined,
                  "uncertainty_recipe_fingerprint": fingerprint}
        rec = TransformRecord(self.spec.id, report, int(arr.size), int(arr.size), perf_counter() - started)
        return AlgorithmResult(EcoDataBundle(ds, context.sources[0].history + (rec,)), self.spec.id, report)


def _extract_training_observations(context: AlgorithmContext, *, verify_edk_response=False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    if verify_edk_response and context.sources:
        _validate_edk_response(context, frame.loc[ok])
    return lons[ok], lats[ok], vals[ok]


def _validate_edk_response(context, retained):
    """EDK predicts the measured response; the drift has separate units."""
    from ecodata.engines.units import UnitEngine

    field = context.sources[0].dataset.get(context.variable)
    if field is None:
        return
    physical = str(field.attrs.get("physical_variable") or "").strip().casefold()
    if physical and "variable" in retained:
        names = {str(v).strip().casefold() for v in retained["variable"].dropna() if str(v).strip()}
        if names - {physical, context.variable.strip().casefold()}:
            raise SchemaError("EDK measured response quantity does not match the declared output physical variable")
    unit = str(field.attrs.get("units") or "").strip()
    if unit:
        measured = {str(v).strip() for name in ("unit", "units") if name in retained
                    for v in retained[name].dropna() if str(v).strip()}
        if any(v != unit and not UnitEngine().equivalent(v, unit) for v in measured):
            raise SchemaError("EDK measured response unit does not match the declared output unit; convert explicitly before fitting")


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
            "optional_resources": ["edk_independent_station_observations"],
            "parameter_domains": {
                "bounded_variogram_fit": [True, False],
                "minimum_drift_cv_r2": [0.05, 0.1, 0.25],
            },
        },
        output_contract={"kind": "rectilinear_grid", "preserves_crs": True, "preserves_unit": True},
    )

    @staticmethod
    def _pressure_drift_context(context, drift, name):
        """Scope only when the actual A pressure values supply the numeric drift."""
        from ecodata.algorithms.open_source_stations import _epoch_for_targets
        from ecodata.algorithms.pressure_plane import scoped_pressure_observations

        if not context.sources or drift is not context.sources[0].dataset or name != context.variable:
            return context,None
        context,pressure=scoped_pressure_observations(context,purpose="Selected-pressure EDK")
        if pressure is None:
            return context,None
        ds=context.sources[0].dataset
        field=ds[context.variable]
        if field.attrs.get("spatial_semantics") not in {"point","point_sample","point_estimate","grid_estimate","cell_mean"}:
            raise SchemaError("Selected-pressure EDK needs an intensive pressure drift field")
        verified_crs=CRS.from_user_input(ds.attrs["crs"])
        if (context.parameters.get("observation_crs")
                and not verified_crs.equals(CRS.from_user_input(context.parameters["observation_crs"]),ignore_axis_order=True)):
            raise SchemaError("Selected-pressure EDK observation CRS conflicts with verified measurements")
        if (context.target_lat is None) != (context.target_lon is None):
            raise SchemaError("Selected-pressure EDK requires both explicit target axes, or neither")
        for axis,requested in (("lat",context.target_lat),("lon",context.target_lon)):
            native=np.asarray(ds[axis].values)
            target=np.asarray(requested) if requested is not None else native
            if (native.ndim != 1 or native.size < 2 or len(np.unique(native)) != native.size
                    or not np.isfinite(native).all() or target.ndim != 1 or not target.size
                    or len(np.unique(target)) != target.size or not np.isfinite(target).all()
                    or target.min()<native.min() or target.max()>native.max()):
                raise SchemaError("Selected-pressure EDK needs finite unique target coordinates inside the actual drift footprint")
        if not np.isfinite(field).all():
            raise SchemaError("Selected-pressure EDK needs complete nonfabricated drift values")
        target_grid=context.parameters.get("target_grid")
        if isinstance(target_grid,xr.Dataset) and "time" in target_grid.coords:
            if _epoch_for_targets(ds.time.values,target_grid,label="Selected-pressure EDK") is None:
                raise SchemaError("Selected-pressure EDK needs a verifiable UTC epoch on declared dated target geometry")
        return replace(context,parameters=dict(context.parameters,observation_crs=ds.attrs["crs"])),pressure

    def compatibility(self, context: AlgorithmContext) -> Compatibility:
        reasons = []
        if context.semantic_type != "continuous":
            reasons.append("EDK 仅支持 continuous 连续物理量")
        if not context.sources:
            reasons.append("缺少目标坐标场或背景场")
        try:
            from .dqm_edk_epoch import scoped

            from .native_nearest_edk import scope as nearest_scope

            context, _ = scoped(context)
            context, _ = nearest_scope(context)
            from .edk_centre_mean import scope as mean_scope
            context, _ = mean_scope(context)
            from .unit_edk_epoch import scope as unit_scope

            context, _ = unit_scope(context)
            from .native_recovered_edk import scope as interior_scope
            context, _, _ = interior_scope(context)
            from .station_rf_edk_epoch import edk_forest_scope as rf_scope
            context, _ = rf_scope(context)
            from .station_rf_surface_edk import KEY as EDK_JOINT, AFFINE_SCOPE as EDK_AFFINE, prepare_edk
            from .edk_primary_peer import KEY as EDK_PRIMARY
            if any(context.parameters.get(k) is True for k in (EDK_JOINT,EDK_AFFINE,EDK_PRIMARY)):
                context, _, _ = prepare_edk(context)
            drift, name = _resolve_drift_dataset(context)
            context, pressure = self._pressure_drift_context(context, drift, name)
            if pressure is not None:
                drift = context.sources[0].dataset
            _extract_training_observations(context, verify_edk_response=True)
            axes = set(drift[name].dims) - {"time"}
            if axes not in ({"lat", "lon"}, {"y", "x"}, {"point"}):
                reasons.append("EDK 辅助漂移场必须是二维网格或点序列；多层数据需要明确选层")
        except (SchemaError,ValueError,TypeError,KeyError) as exc:
            reasons.append(str(exc))
        return Compatibility(not reasons, tuple(reasons))

    def run(self, context: AlgorithmContext) -> AlgorithmResult:
        from ecodata.engines.fusion import KrigingOptions, SpatialFusionEngine

        check = self.compatibility(context)
        if not check.eligible:
            raise SchemaError("; ".join(check.reasons))
        started = perf_counter()

        from .dqm_edk_epoch import scoped

        from .native_nearest_edk import scope as nearest_scope

        context, dqm_epoch = scoped(context)
        context, nearest_epoch = nearest_scope(context)
        from .edk_centre_mean import scope as mean_scope
        context, mean_epoch=mean_scope(context)
        from .unit_edk_epoch import scope as unit_scope

        context, unit_epoch = unit_scope(context)
        from .native_recovered_edk import scope as interior_scope
        context, interior_epoch, repair_receipt = interior_scope(context)
        from .station_rf_edk_epoch import edk_forest_scope as rf_scope
        context, rf_epoch = rf_scope(context)
        from .station_rf_surface_edk import KEY as EDK_JOINT, AFFINE_SCOPE as EDK_AFFINE, prepare_edk, finish_edk
        forest_native=forest_fit=None
        from .edk_primary_peer import KEY as EDK_PRIMARY, FLAG as EDK_PRIMARY_PROOF
        if any(context.parameters.get(k) is True for k in (EDK_JOINT,EDK_AFFINE,EDK_PRIMARY)):
            context,forest_native,forest_fit=prepare_edk(context)
        drift_ds, drift_var = _resolve_drift_dataset(context)
        context,pressure = self._pressure_drift_context(context,drift_ds,drift_var)
        ox, oy, ovals = _extract_training_observations(context, verify_edk_response=True)
        src_ds = context.sources[0].dataset
        if pressure is not None:
            drift_ds = src_ds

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
        # This EDK evaluates a predictive value at each query coordinate.
        # A cell-area drift covariate supplies information, not areal support
        # for the prediction itself (no destination-area integration occurs).
        from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

        spatial_support = "point" if out_dims == ("point",) else "grid_estimate"
        attrs.update(spatial_semantics=spatial_support, source_role="model_estimate",
                     areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
                     ecodata_resource_provenance="model_estimate",
                     spatial_support_basis="point predictions at query coordinates; no destination-area integration")
        if "spatial_statistic" in attrs:
            attrs["source_spatial_statistic"] = attrs.pop("spatial_statistic")
        out_ds = xr.Dataset(
            {
                context.variable: (out_dims, grid_field, attrs),
                "uncertainty": (out_dims, np.sqrt(grid_var), {"units": attrs.get("units", "1")}),
            },
            coords=out_coords,
            attrs=dict(src_ds.attrs, fusion_method="external_drift_kriging", spatial_semantics=spatial_support,
                       areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
                       source_role="model_estimate", ecodata_resource_provenance="model_estimate"),
        )
        diag=dict(diag,parent_input_role="numeric_external_drift" if drift_ds is src_ds and drift_var==context.variable else "target_geometry",
                  parent_numeric_values_used=drift_ds is src_ds and drift_var==context.variable)
        if dqm_epoch is not None:
            out_ds = out_ds.assign_coords(time=dqm_epoch)
            out_ds.attrs["time_basis"] = "UTC"
            out_ds[context.variable].attrs["temporal_semantics"] = "instantaneous"
            if src_ds.attrs.get("bias_adjustment_applied") == "bias.xsdba_eqm":
                diag.update(measured_epoch=str(dqm_epoch.values), actual_verified_eqm_drift=True,
                            conditional_kriging_uncertainty_not_published=True)
                # The conditional variogram error does not include the
                # estimated quantile fit or uncertainty of the model drift.
                out_ds = out_ds.drop_vars("uncertainty")
            else:
                diag.update(measured_epoch=str(dqm_epoch.values), actual_verified_dqm_drift=True)
        if nearest_epoch is not None:
            out_ds = out_ds.assign_coords(time=nearest_epoch)
            out_ds.attrs["time_basis"] = "UTC"
            diag.update(measured_epoch=str(nearest_epoch.values),actual_verified_nearest_drift=True)
        if mean_epoch is not None:
            out_ds=out_ds.assign_coords(time=mean_epoch).drop_vars("uncertainty")
            out_ds.attrs["time_basis"]="UTC"
            diag.update(actual_same_utc_measured_EDK_before_centre_mean=True,
                        conditional_kriging_uncertainty_not_published=True)
        if unit_epoch is not None:
            out_ds=out_ds.assign_coords(time=unit_epoch).drop_vars("uncertainty")
            out_ds.attrs["time_basis"]="UTC"
            diag.update(measured_epoch=str(unit_epoch.values),actual_verified_unit_drift=True,
                        conditional_kriging_uncertainty_not_published=True)
        if rf_epoch is not None:
            out_ds = out_ds.assign_coords(time=rf_epoch).drop_vars("uncertainty")
            out_ds.attrs.update(time_basis="UTC", algorithm_id=self.spec.id, data_role="external_drift_model_estimate")
            out_ds[context.variable].attrs["temporal_semantics"] = "instantaneous"
            diag.update(measured_epoch=str(rf_epoch.values), actual_verified_rf_drift=True,
                        disjoint_original_surface_fit=True, conditional_kriging_uncertainty_not_published=True)
        if interior_epoch is not None:
            out_ds = out_ds.assign_coords(time=interior_epoch)
            out_ds.attrs["time_basis"] = "UTC"
            diag.update(repair_receipt, measured_epoch=str(interior_epoch.values))
        if pressure is not None:
            out_ds=out_ds.assign_coords({pressure.name:pressure,"time":src_ds.time})
            out_ds.attrs["time_basis"]="UTC"
            diag.update(selected_pressure=dict(coordinate=pressure.name,value=float(pressure.item()),unit=pressure.attrs["units"]),
                        measured_epoch=str(src_ds.time.values))
        if forest_native is not None:
            out_ds=finish_edk(out_ds,diag,forest_native,forest_fit)
            if context.parameters.get(EDK_PRIMARY) is True:
                diag[EDK_PRIMARY_PROOF]=True
        if context.parameters.get(EDK_AFFINE) is True:
            out_ds.attrs.update(algorithm_id=self.spec.id,edk_named_affine_requires_live_parent=True)
        rec = TransformRecord(self.spec.id, diag, len(ovals), int(grid_field.size), perf_counter() - started)
        if pressure is not None:
            # Keep only pseudonymous identities in the live record; the
            # downstream correction must not recycle a fitter's measurements.
            from .gp_pressure_parent import cohort_receipt

            rec = replace(rec, parameters={**diag, "_verified_pressure_training_cohort":
                cohort_receipt(context, context.observations.iloc[uniq_idx])})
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

    @staticmethod
    def _pressure_context(context):
        from ecodata.algorithms.pressure_plane import scoped_pressure_observations

        return scoped_pressure_observations(context, purpose="Selected-pressure dynamic calibration")

    def compatibility(self, context: AlgorithmContext) -> Compatibility:
        reasons = []
        if not context.sources or context.variable not in context.sources[0].dataset:
            reasons.append(f"缺少待校准变量 {context.variable}")
        else:
            field = context.sources[0].dataset[context.variable]
            if (context.semantic_type == "multidimensional_array" or
                    ("feature" in field.dims and context.sources[0].dataset.attrs.get("processing_stage")
                     == "semantic_cross_scale_feature_preparation")):
                return Compatibility(False, (
                    "动态订正需要明确且单一物理量的背景场；多单位的标准化特征栈 (mixed feature stack) 不能直接交给标量订正",
                ))
            if "category" in field.dims and field.attrs.get("spatial_semantics") == "category_fraction":
                return Compatibility(False, (
                    "动态订正需要一个可定位的标量；不能把完整的组成比例 (compositional category fractions) 当成单项订正，类别之和须保持 1",
                ))
            from .prior_graph_replay import DOUBLE_CORRECTION

            attrs = context.sources[0].dataset.attrs
            if attrs.get("calibration_signature") or attrs.get("bias_adjustment_applied"):
                return Compatibility(False, (DOUBLE_CORRECTION,))
        try:
            from .s2_dynamic_sample_clock import scope as s2_clock

            from .primary_dynamic_prior import active as primary_prior

            prior=primary_prior(context) if context.sources and context.variable in context.sources[0].dataset else None
            s2_clock(context)
            context,_=self._pressure_context(context)
            ox, oy, observed = _extract_training_observations(context)
            if context.sources and context.variable in context.sources[0].dataset:
                ds = context.sources[0].dataset
                field = ds[context.variable]
                field = (prior.background if prior is not None
                         else field.mean('time', skipna=True) if 'time' in field.dims else field)
                if {'lat', 'lon'} <= set(ds.dims):
                    background = _sample_2d_at(field, 'lon', 'lat', ox, oy)
                elif 'point' in ds.dims and 'lat' in ds and 'lon' in ds:
                    background = _sample_spatial_points(ds.lon.values, ds.lat.values, field.values, ox, oy)
                else:
                    raise SchemaError('动态订正需要可定位的背景场')
                valid = np.isfinite(background) & np.isfinite(observed)
                if valid.sum() < 12 or np.std(background[valid]) < 1e-9:
                    reasons.append('有效训练配对样本不足或背景场恒定，无法执行动态状态选择')
        except (SchemaError,ValueError,TypeError,KeyError) as exc:
            reasons.append(str(exc))
        return Compatibility(not reasons, tuple(reasons))

    def run(self, context: AlgorithmContext) -> AlgorithmResult:
        from .dynamic_regime_selection import (apply_frozen_policy, resolve_scale_budget,
                                               run_dynamic_regime_workflow, split_honest_blocks)
        from .primary_dynamic_prior import active as primary_prior

        check = self.compatibility(context)
        if not check.eligible:
            raise SchemaError("; ".join(check.reasons))
        started = perf_counter()

        from .s2_dynamic_sample_clock import scope as s2_clock, verify_output as validate_s2_output

        optical=s2_clock(context)
        prior=primary_prior(context)
        context,pressure=self._pressure_context(context)
        ox, oy, ovals = _extract_training_observations(context)
        ds = context.sources[0].dataset.copy(deep=True)
        field = ds[context.variable]
        arr = np.asarray(field.values, dtype=float)
        dims = field.dims

        # Sample model background at training station positions.
        if "lat" in ds.dims and "lon" in ds.dims:
            bg_field = (prior.background if prior is not None
                        else field.mean(dim="time", skipna=True) if "time" in dims else field)
            bg_at_obs = _sample_2d_at(bg_field, "lon", "lat", ox, oy)
            lon_grid = np.asarray(ds["lon"].values, dtype=float)
            lat_grid = np.asarray(ds["lat"].values, dtype=float)
            # Keep the original axis order when mapping the frozen spatial
            # rule back to a field with a nonstandard dimension order.
            spatial_dims = tuple(dim for dim in dims if dim != "time")
            glon, glat = np.meshgrid(lon_grid, lat_grid, indexing="ij" if spatial_dims[0] == "lon" else "xy")
            all_lon = glon.ravel()
            all_lat = glat.ravel()
            all_bg = np.asarray(bg_field.transpose(*spatial_dims).values, dtype=float).ravel()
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

        from .uniform_routing import PEAK_LIMIT, uniform_first

        # Hold out physical locations, not arbitrary adjacent rows. Repeated
        # measurements at one location must stay together across all stages.
        if prior is not None:
            block_ids = prior.block_ids[ok]
        else:
            _, block_ids = np.unique(np.column_stack((lon_tr, lat_tr)), axis=0, return_inverse=True)
            block_ids = block_ids.ravel()
            if np.unique(block_ids).size < 3:
                raise SchemaError("动态订正需要至少 3 个独立位置进行拟合、验证和确认")
        discovery = split_honest_blocks(block_ids)
        fit = discovery["discovery"]
        if prior is not None and (fit.sum() < 8 or np.std(bg_tr[fit]) < 1e-9):
            raise SchemaError("Earlier surveyed discovery groups do not support a varying primary background fit")
        if fit.sum() < 2 or np.std(bg_tr[fit]) < 1e-9:
            raise SchemaError("拟合样本的背景场恒定或有效样本不足，无法执行统一订正")
        sl_g, ic_g = np.polyfit(bg_tr[fit], y_tr[fit], 1)

        def _checked_slope(slope):
            if optical is not None and optical.toa and (not np.isfinite(slope) or not .1<=slope<=10.):
                raise SchemaError("Dynamic L1C TOA fit has an invalid radiometric slope; no automatic clipping")
            return np.clip(slope,.1,10.)

        if optical is not None and optical.toa:
            _checked_slope(sl_g)

        x_obs = pd.DataFrame({"bg_val": bg_tr, "longitude": lon_tr, "latitude": lat_tr})
        margin = float(context.parameters.get("min_relative_gain", 0.01))
        wins = float(context.parameters.get("min_block_win_fraction", 0.5))
        global_pred = sl_g * bg_tr + ic_g
        budget = resolve_scale_budget(len(bg_tr), block_ids)
        routing = uniform_first(
            x_obs.loc[fit], {"background": bg_tr[fit], "Global_LR": global_pred[fit]},
            y_tr[fit], block_ids[fit], "background", budget,
            margin, wins, PEAK_LIMIT)
        # This plugin proposes a calibration for the outer pipeline to score.
        # A locally fitted tree may replace that calibration only on validation.
        cal_spatial = sl_g * all_bg + ic_g
        res = {"verdict": "PRUNED_TO_GLOBAL"}
        threshold = axis = None
        decision = "Global_LR"
        if routing["launch_groups"]:
            from sklearn.tree import DecisionTreeRegressor
            from .dynamic_regime_selection import RegimeCondition, RegimeNode

            # Learn one observable split on development residuals. A fixed
            # median of background values can miss a localized spatial bias.
            stump = DecisionTreeRegressor(max_depth=1, min_samples_leaf=budget.min_leaf_samples,
                                          random_state=20261205)
            stump.fit(x_obs.loc[fit], y_tr[fit] - global_pred[fit])
            if stump.tree_.node_count > 1:
                axis = x_obs.columns[stump.tree_.feature[0]]
                threshold = float(stump.tree_.threshold[0])

        if threshold is not None:
            upper = x_obs[axis].to_numpy() > threshold

            def _params(mask):
                idx = fit & mask
                if (idx.sum() >= budget.min_leaf_samples and np.std(bg_tr[idx]) > 1e-9
                        and np.unique(block_ids[idx]).size >= budget.min_independent_units):
                    sl, ic = np.polyfit(bg_tr[idx], y_tr[idx], 1)
                    return float(_checked_slope(sl)), float(ic)
                return float(sl_g), float(ic_g)

            params = {"Global_LR": (sl_g, ic_g), "Regime_High": _params(upper),
                      "Regime_Low": _params(~upper)}

            def _predictions(bg):
                return {k: sl * bg + ic for k, (sl, ic) in params.items()}

            tree = RegimeNode(
                node_id="root", candidate_id="Global_LR",
                condition=RegimeCondition(feature=axis, op=">", threshold=threshold),
                left=RegimeNode(node_id="hi", candidate_id="Regime_High"),
                right=RegimeNode(node_id="lo", candidate_id="Regime_Low"))
            res = run_dynamic_regime_workflow(
                X_obs=x_obs, predictions=_predictions(bg_tr), y_true=y_tr, block_ids=block_ids,
                proposed_tree=tree, observable_features=list(x_obs), baseline_id="Global_LR",
                min_relative_gain=margin, min_block_win_fraction=wins, respect_explicit_leaves=True,
                fallback_to_honest_sklearn_on_collapse=True)
            if res["verdict"] == "DYNAMIC_VALIDATED":
                x_all = pd.DataFrame({"bg_val": all_bg, "longitude": all_lon, "latitude": all_lat})
                cal_spatial, _ = apply_frozen_policy(res["frozen_tree"], x_all, _predictions(all_bg))
                decision = "dynamic"
        cal_spatial = np.asarray(cal_spatial, dtype=float)
        if "time" in dims:
            spatial_shape = tuple(ds.sizes[d] for d in dims if d != "time")
            cal_2d = cal_spatial.reshape(spatial_shape)
            base_2d = np.where(np.abs(all_bg.reshape(spatial_shape)) > 1e-9, all_bg.reshape(spatial_shape), np.nan)
            if optical is not None and optical.toa:
                raw_factor=cal_2d/base_2d
                if not np.isfinite(raw_factor).all() or np.any((raw_factor<.1)|(raw_factor>10.)):
                    raise SchemaError("Dynamic L1C TOA fit cannot apply an undefined or clipped optical adjustment")
                ratio_2d=raw_factor
            elif prior is not None:
                ratio_2d = cal_2d/base_2d
                if not np.isfinite(ratio_2d).all() or np.any((ratio_2d<.1)|(ratio_2d>10.)):
                    raise SchemaError("Earlier declared-weighted Kelvin calibration cannot apply an undefined or clipped factor")
            else:
                ratio_2d = np.where(np.isfinite(base_2d), np.clip(cal_2d / base_2d, 0.1, 10.0), 1.0)
            out_arr = np.asarray(field.values, dtype=float) * np.expand_dims(ratio_2d, dims.index("time"))
        else:
            out_arr = cal_spatial.reshape(arr.shape)
        if optical is not None:
            validate_s2_output(out_arr,optical)
        elif prior is not None:
            if not np.isfinite(out_arr).all() or np.any(out_arr<=0):
                raise SchemaError("Declared-weighted dynamic calibration must retain finite positive Kelvin estimates")
        elif context.model_constraints.get("nonnegative"):
            out_arr = np.maximum(0.0, out_arr)

        ds[context.variable] = xr.DataArray(out_arr, dims=dims, coords=field.coords, attrs=dict(field.attrs))
        if optical is not None or prior is not None:
            role=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
            ds.attrs.update(role)
            ds[context.variable].attrs.update(role)
        if prior is not None:
            # Fixed coefficients never establish a model-error covariance or
            # an uncertainty to propagate through this nonlinear fit.
            ds.attrs.pop("uncertainty_covariance_assumption",None)
        ds.attrs["bias_adjustment_applied"] = self.spec.id
        report = {"decision": decision, "verdict": res["verdict"], "threshold": threshold,
                  "initial_split_feature": axis, "uniform_routing": routing, "fit_rows": int(fit.sum()),
                  "split_blocks": discovery["block_counts"], "bias_adjustment_applied": self.spec.id}
        if optical is not None:
            report.update(verified_same_band_S2_native_sample_UTC=list(optical.native_utc),S2_output_is_modeled_reflectance=True)
            if optical.toa:
                report.update(verified_S2_harmonized_L1C_TOA_sample_clock=True,
                              independent_toa_measurement_fingerprint=optical.measured_source_fingerprint,
                              optical_calibration_scope="development_only",
                              test_used_for_fitting_or_scoring=False,physical_optical_clipping_used=False)
        if prior is not None:
            receipt_key=("verified_native_areal_dynamic" if prior.receipt.get("independent_native_areal_dynamic")
                         else "verified_primary_dynamic")
            report.update({receipt_key:prior.receipt},
                          earlier_disjoint_discovery_validation_confirmation=discovery["block_counts"],
                          fit_scope="earlier_development_only",external_acceptance_scored=False)
        if pressure is not None:
            report.update(selected_pressure=dict(coordinate=pressure.name,value=float(pressure.item()),unit=pressure.attrs["units"]),
                          independently_bound_measured_snapshot=True,observed_pressure_fit_scope="train_only")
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
