"""Narrow redundant gap request after an executed complete raster snapshot."""

import numpy as np
from pyproj import CRS
from pyproj.exceptions import CRSError

from .raster_reconstruction_task import _utc_declared
from .unchanged_time_support import _matches_time_coordinate


SCOPES = {
    ("fusion.spatiotemporal_detail", "reconstruction.grid_gap_cubic"): "live_detail_hourly_gap",
    ("fusion.spatiotemporal_detail", "reconstruction.grid_gap_nearest"): "live_detail_hourly_gap",
    ("fusion.spatiotemporal_detail", "reconstruction.grid_gap_linear"): "live_detail_hourly_gap",
    ("fusion.quality_aware", "reconstruction.grid_gap_nearest"): "qa_current_instant",
    ("station.metpy_barnes", "reconstruction.grid_gap_nearest"): "instant",
    ("station.metpy_natural_neighbor", "reconstruction.grid_gap_nearest"): "instant",
    ("station.pykrige_regression", "reconstruction.grid_gap_cubic"): "instant",
    ("fusion.station_rf_weather", "reconstruction.grid_gap_cubic"): "rf_current_instant",
    ("fusion.station_rf_weather", "reconstruction.grid_gap_linear"): "rf_current_instant",
    ("fusion.station_rf_weather", "reconstruction.grid_gap_nearest"): "rf_current_instant",
    ("fusion.station_rf_weather", "reconstruction.prior_grid_forest"): "rf_current_instant",
    ("fusion.station_rf_joint", "reconstruction.grid_gap_cubic"): "rf_current_instant",
    ("fusion.station_rf_joint", "reconstruction.grid_gap_linear"): "rf_current_instant",
    ("fusion.station_rf_joint", "reconstruction.grid_gap_nearest"): "rf_current_instant",
    ("fusion.station_rf_background", "reconstruction.prior_grid_forest"): "rf_current_instant",
    ("fusion.station_rf_joint", "reconstruction.prior_grid_forest"): "rf_current_instant",
    ("fusion.station_rf_background", "reconstruction.grid_gap_linear"): "rf_current_instant",
    ("fusion.station_rf_background", "reconstruction.grid_gap_cubic"): "rf_current_instant",
    ("fusion.station_rf_background", "reconstruction.grid_gap_nearest"): "rf_current_instant",
    ("raster_task.spatial.bilinear", "reconstruction.grid_gap_nearest"): "interior_bilinear_interval",
    ("fusion.visible_anchor_residual", "reconstruction.grid_gap_cubic"): "visible_finite_instants",
    ("raster_task.spatial.bilinear", "reconstruction.grid_gap_linear"): "interior_bilinear_interval",
    ("raster_task.spatial.bilinear", "reconstruction.prior_grid_forest"): "interior_bilinear_interval",
    ("raster_task.spatial.bilinear", "reconstruction.grid_gap_cubic"): "interior_bilinear_interval",
    ("station.metpy_natural_neighbor", "reconstruction.grid_gap_cubic"): "instant",
    ("station.metpy_cressman", "reconstruction.grid_gap_cubic"): "instant",
    ("station.metpy_linear", "reconstruction.grid_gap_nearest"): "instant",
    ("station.metpy_linear", "reconstruction.grid_gap_linear"): "instant",
    ("fusion.gp_residual", "reconstruction.grid_gap_cubic"): "gp_instant",
    ("station.pykrige_universal3d", "reconstruction.grid_gap_cubic"): "verified_height_snapshot",
    ("station.metpy_natural_neighbor", "reconstruction.grid_gap_linear"): "instant",
    ("station.pykrige_regression", "reconstruction.grid_gap_nearest"): "instant",
    ("station.pykrige_ordinary", "reconstruction.grid_gap_linear"): "instant",
    ("station.pykrige_ordinary", "reconstruction.grid_gap_nearest"): "instant",
    ("station.pykrige_ordinary", "reconstruction.prior_grid_forest"): "instant",
    ("station.metpy_barnes", "reconstruction.grid_gap_linear"): "instant",
    ("station.metpy_barnes", "reconstruction.prior_grid_forest"): "instant",
    ("station.pykrige_regression", "reconstruction.prior_grid_forest"): "instant",
    ("fusion.idw", "reconstruction.grid_gap_nearest"): "instant",
    ("fusion.idw", "reconstruction.grid_gap_linear"): "instant",
    ("raster_task.coarse_consistency", "reconstruction.grid_gap_nearest"): "coarse_interval",
    ("raster_task.coarse_consistency", "reconstruction.grid_gap_linear"): "coarse_interval",
    ("raster_task.coarse_consistency", "reconstruction.prior_grid_forest"): "coarse_interval",
    ("temporal.xclim_statistics", "reconstruction.grid_gap_linear"): "xclim_interval_series",
    ("temporal.xclim_statistics", "reconstruction.grid_gap_nearest"): "xclim_interval_series",
    ("temporal.xclim_statistics", "reconstruction.grid_gap_cubic"): "xclim_interval_series",
    ("raster_task.spatial.xarray_cubic", "reconstruction.grid_gap_cubic"): "cubic_interval",
    ("raster_task.spatial.xarray_cubic", "reconstruction.grid_gap_linear"): "cubic_interval",
    ("station.metpy_natural_neighbor", "reconstruction.prior_grid_forest"): "instant",
    ("station.metpy_cressman", "reconstruction.prior_grid_forest"): "instant",
    ("station.metpy_linear", "reconstruction.prior_grid_forest"): "instant",
    ("station.metpy_linear", "reconstruction.grid_gap_cubic"): "instant",
    ("station.pykrige_universal", "reconstruction.prior_grid_forest"): "instant",
    ("fusion.kriging_edk", "reconstruction.prior_grid_forest"): "edk_pressure",
    ("raster_task.spatial.nearest", "reconstruction.grid_gap_cubic"): "nearest_interval",
    ("raster_task.spatial.nearest", "reconstruction.grid_gap_nearest"): "interior_nearest_interval",
    ("raster_task.spatial.nearest", "reconstruction.prior_grid_forest"): "interior_nearest_interval",
    ("temporal.semantic", "reconstruction.grid_gap_nearest"): "interval_series",
    ("temporal.semantic", "reconstruction.prior_grid_forest"): "interval_series",
    ("temporal.semantic_resample", "reconstruction.grid_gap_nearest"): "interval_series",
    ("station.metpy_barnes", "reconstruction.grid_gap_cubic"): "instant",
    ("station.pykrige_universal", "reconstruction.grid_gap_cubic"): "instant",
    ("station.pykrige_universal", "reconstruction.grid_gap_nearest"): "instant",
    ("raster_task.station.pykrige_ordinary", "reconstruction.grid_gap_cubic"): "interval",
    ("raster_task.station.pykrige_ordinary", "reconstruction.grid_gap_linear"): "interior_raster_ordinary_interval",
    ("raster_task.station.pykrige_ordinary", "reconstruction.grid_gap_nearest"): "interval",
    ("raster_task.station.pykrige_ordinary", "reconstruction.prior_grid_forest"): "interval",
    ("raster_task.station.metpy_linear", "reconstruction.prior_grid_forest"): "interval",
    ("raster_task.station.metpy_linear", "reconstruction.grid_gap_linear"): "interval",
    ("raster_task.station.metpy_linear", "reconstruction.grid_gap_nearest"): "interval",
    ("spatial.median_filter", "reconstruction.grid_gap_cubic"): "median_interval",
    ("spatial.median_filter", "reconstruction.grid_gap_linear"): "median_interval",
    ("raster_task.fusion.idw", "reconstruction.grid_gap_linear"): "interval",
    ("raster_task.fusion.idw", "reconstruction.grid_gap_cubic"): "interval",
    ("raster_task.fusion.idw", "reconstruction.prior_grid_forest"): "interval",
}


def complete_gap_snapshot_noop(context, parent_algorithm, parent_report, requested):
    """Only the executor supplies a proven direct producer plus execution report."""
    scope = SCOPES.get((parent_algorithm, requested))
    verified_forest_request = (requested=="reconstruction.prior_grid_forest"
                               and parent_algorithm in {"fusion.station_rf_weather","fusion.station_rf_joint"})
    if (scope is None or len(context.sources) != 1 or context.semantic_type != "continuous"
            or (context.parameters.get("grid_gap_recovery") is not True and not verified_forest_request)):
        return None
    ds = context.sources[0].dataset
    field = ds.get(context.variable)
    if scope == "rf_current_instant" and field is not None and requested.startswith("reconstruction.grid_gap_"):
        from .dag import DAGError
        from .raster_gap_prediction import check_station_forest_gap_target

        try:
            check_station_forest_gap_target(context, ds, field)
        except ValueError as exc:
            raise DAGError(str(exc), details={"kind": "input_contract"}) from exc
    if scope=="live_detail_hourly_gap":
        import xarray as xr
        from .dag import DAGError
        from .temporal_native_grid import complete_live_detail_hours

        target=context.parameters.get("target_grid")
        if (any(expected is not None and not np.array_equal(expected,ds[axis])
                for axis,expected in (("lat",context.target_lat),("lon",context.target_lon)))
                or (target is not None and (not isinstance(target,xr.Dataset) or target.data_vars
                    or target.attrs.get("crs")!=ds.attrs.get("crs")
                    or set(target.coords)!={"lat","lon"}
                    or any(not np.array_equal(target[axis],ds[axis]) for axis in ("lat","lon"))))
                or any(context.parameters.get(k) is not None for k in
                       ("timestamps","raster_target_times","raster_successor_target_timestamps","target_time_frequency"))):
            raise DAGError("Spatial gap recovery cannot replace a distinct requested grid or time range",
                           details={"kind":"input_contract"})
        proof=complete_live_detail_hours(context,"linear")
        if proof:
            method=requested.rsplit("_",1)[-1].upper()
            return dict(proof,reason_code=f"EXACT_DETAIL_NATIVE_RASTER_COMPLETE_BEFORE_{method}_GAP",cells_to_reconstruct=0)
        return None
    if scope=="visible_finite_instants":
        from .visible_finite_gap_noop import noop as visible_noop

        return visible_noop(context,field,parent_report or {})
    series = scope in {"interval_series", "xclim_interval_series"}
    dims = (("time", "lat", "lon") if series else ("z", "lat", "lon")
            if scope=="verified_height_snapshot" else ("lat", "lon"))
    if (field is None or field.dims != dims or min(field.sizes[a] for a in ("lat", "lon")) < 2 or field.size > 2_000_000
            or field.dtype.kind not in "fiu" or "time" not in field.coords
            or any(not field.attrs.get(key) for key in ("physical_variable", "units"))):
        return None
    try:
        if not CRS.from_user_input(ds.attrs["crs"]).is_geographic:
            return None
    except (KeyError, CRSError, TypeError, ValueError):
        return None
    for axis in ("lat", "lon"):
        if axis not in field.coords or field[axis].dims != (axis,) or field[axis].dtype.kind not in "fiu":
            return None
        values = field[axis].values
        limit = 90 if axis == "lat" else 180
        if not np.isfinite(values).all() or np.max(np.abs(values)) > limit:
            return None
        diffs = np.diff(values.astype(float))
        if not (np.all(diffs > 0) or np.all(diffs < 0)):
            return None
    time = field.time
    tdims=("time",) if series else ()
    if (time.dims != tdims or time.dtype.kind != "M" or np.isnat(time.values).any() or not _utc_declared(ds,field)
            or not np.isfinite(field.values).all()):
        return None
    bound = time.attrs.get("bounds") or time.encoding.get("bounds")
    if (parent_algorithm,requested) in {
            ("spatial.median_filter","reconstruction.grid_gap_linear"),
            ("raster_task.spatial.nearest","reconstruction.grid_gap_nearest"),
            ("raster_task.station.pykrige_ordinary","reconstruction.grid_gap_linear"),
    }:
        from pandas import DatetimeIndex
        for axis,target in (("lat",context.target_lat),("lon",context.target_lon)):
            if target is not None and not np.array_equal(ds[axis],target):
                return None
        if (labels := context.parameters.get("raster_target_times")) is not None:
            try:
                clock=DatetimeIndex(labels)
            except (ValueError,TypeError,OverflowError):
                return None
            if clock.tz is not None or len(clock)!=1 or clock.hasnans or clock.values[0]!=time.values:
                return None
    report = parent_report or {}
    semantics = field.attrs.get("temporal_semantics", ds.attrs.get("temporal_semantics"))
    if scope in {"interval", "nearest_interval", "interior_nearest_interval", "interior_bilinear_interval", "interior_raster_ordinary_interval",
                 "cubic_interval", "median_interval", "interval_series", "xclim_interval_series", "coarse_interval"}:
        verified_op = (report.get("exact_singleton_snapshot") is True if scope=="interval"
                       else report.get("upstream")=="spatial.nearest" if scope=="nearest_interval"
                       else report.get("upstream")=="spatial.nearest" and report.get("boundary_extended_pixels")==0 if scope=="interior_nearest_interval"
                       else report.get("upstream")=="spatial.bilinear" and report.get("boundary_extended_pixels")==0 if scope=="interior_bilinear_interval"
                       else (report.get("upstream")=="station.pykrige_ordinary" and report.get("exact_singleton_snapshot") is True
                             and report.get("boundary_extended_pixels")==0) if scope=="interior_raster_ordinary_interval"
                       else report.get("upstream")=="spatial.xarray_cubic" if scope=="cubic_interval"
                       else (report.get("training") is False and report.get("size")==3
                             and report.get("boundary")=="reflect") if scope=="median_interval"
                       else report.get("backend")=="xclim" if scope=="xclim_interval_series"
                       else (report.get("solver")=="OSQP" and report.get("solver_status") in {"optimal","optimal_inaccurate"}
                             and isinstance(report.get("coarse_max_abs_error"),(float,int))
                             and 0<=report["coarse_max_abs_error"]<=1e-5) if scope=="coarse_interval"
                       else report.get("status")=="PASS")
        if not (semantics in {"mean", "interval_mean", "accumulation", "interval_total"}
                and verified_op and bound and bound in ds and _matches_time_coordinate(time, ds[bound])):
            return None
        if scope=="coarse_interval":
            from ecodata.spatial.regridding import uses_unverified_centre_support

            if field.attrs.get("spatial_semantics") not in {"cell_mean","flux"} or uses_unverified_centre_support(ds,context.variable):
                return None
        if series:
            edges=ds[bound]
            if edges.dtype.kind!="M" or len(time)<2 or np.isnat(edges.values).any():
                return None
            stamps=time.values
            starts,stops=edges.values.T
            if not (np.all(starts<stops) and np.all(np.diff(stamps)>np.timedelta64(0,"ns"))
                    and np.array_equal(starts[1:],stops[:-1])
                    and np.all(starts<=stamps) and np.all(stamps<=stops)):
                return None
            if scope=="xclim_interval_series":
                counts=ds.get("contributing_sample_count")
                if counts is None or counts.dims not in {("time",),field.dims} or counts.dtype.kind not in "iu":
                    return None
                expected=(stops-starts).reshape((-1,)+(1,)*(counts.ndim-1))
                days=counts.values.astype("timedelta64[D]")
                if (counts.values<=0).any() or not np.all(days==expected):
                    return None
    else:
        epoch_key = "verified_observation_epoch"
        if scope=="gp_instant":
            count=report.get("training_count")
            if (set(field.coords)!={"lat","lon","time"} or type(count) is not int or count<3
                    or report.get("reference_used") is not False or "background_plus_residual" not in report.get("stages",())
                    or field.attrs.get("source_role",ds.attrs.get("source_role"))!="model_estimate"):
                return None
            epoch_key="verified_native_utc_gp_epoch"
        if scope in {"qa_current_instant","rf_current_instant"}:
            bundle=context.sources[0]
            event=bundle.history[-1] if bundle.history else None
            from .station_rf_native_roles import CLOCK
            from .native_nearest_edk import _protected

            if (not event or event.method!=parent_algorithm or set(field.coords)!={"lat","lon","time"}
                    or _protected(ds.attrs,field.attrs)
                    or field.attrs.get("spatial_semantics")!="grid_estimate"):
                return None
            if scope=="qa_current_instant":
                if (report.get("test_used_for_fitting_or_weighting") is not False
                        or not event.parameters.get("verified_affine_quality_station_keys")
                        or event.parameters.get("verified_affine_quality_epoch")!=str(time.values)):
                    return None
                report={**report,"verified_observation_epoch":str(time.values)}
            else:
                if (event.parameters.get(CLOCK)!=str(time.values)
                        or event.parameters.get("estimated_at_grid_centres_not_measured") is not True):
                    return None
                epoch_key=CLOCK
                weather_cubic=(parent_algorithm,requested)==("fusion.station_rf_weather","reconstruction.grid_gap_cubic")
                if (parent_algorithm in {"fusion.station_rf_background","fusion.station_rf_joint"}
                        or requested=="reconstruction.prior_grid_forest" or weather_cubic):
                    if weather_cubic and any(context.parameters.get(k) is not None for k in (
                            "timestamps","raster_successor_target_timestamps","target_time_frequency")):
                        return None
                    from .raster_nearest_snapshot import same_rf_snapshot_geometry

                    if not same_rf_snapshot_geometry(context,ds,time):
                        return None
                    if (requested_time := context.parameters.get("raster_target_times")) is not None:
                        from pandas import DatetimeIndex

                        try:clock=DatetimeIndex(requested_time)
                        except (ValueError,TypeError,OverflowError):return None
                        if len(clock)!=1 or clock.tz is not None or clock.hasnans or clock.values[0]!=time.values:
                            return None
        if scope == "edk_pressure":
            from .pressure_plane import _pressure_axes, _verified_values
            from ecodata.core.exceptions import SchemaError

            actual = _pressure_axes(field)
            if len(actual)!=1 or actual[0].dims or report.get("parent_numeric_values_used") is not True:
                return None
            level,=actual
            try:
                _verified_values(level)
            except (ValueError, TypeError, SchemaError):
                return None
            if report.get("selected_pressure") != dict(coordinate=level.name,value=float(level.item()),unit=level.attrs["units"]):
                return None
            epoch_key="measured_epoch"
        if scope=="verified_height_snapshot":
            height=field.z
            datum = height.attrs.get("vertical_datum")
            if (height.dims!=("z",) or height.size<1 or height.dtype.kind not in "fiu"
                    or not np.isfinite(height).all() or len(np.unique(height.values))!=height.size
                    or height.attrs.get("units")!="m" or not isinstance(datum,str)
                    or datum.strip().casefold() in {"", "unknown", "none", "nan"}
                    or ds.attrs.get("vertical_datum")!=datum
                    or report.get("backend")!="PyKrige" or report.get("method")!="universal3d"
                    or report.get("test_used_for_fitting") is not False
                    or report.get("target_elevations_m")!=[float(level) for level in height.values]):
                return None
        if (semantics not in {"instant", "instantaneous", "point_in_time"}
                or bound or "time_bounds" in ds or report.get(epoch_key) != str(time.values)):
            return None
    receipt=dict(status="SKIPPED_NO_NEW_INFORMATION", executed=False,
                 reason="Actual complete verified UTC raster has no remaining cells for the requested gap recovery",
                 preserved_source_index=0, cells_to_reconstruct=0, kept_values=int(field.size),
                 actual_bounds_preserved=bool(bound), parent_operation=parent_algorithm)
    if time.dims:
        receipt.update(reason_code="FINITE_EXECUTED_CONTIGUOUS_INTERVALS_WITH_NO_GAP",
                       verified_continuous_intervals=len(time))
    else:
        receipt.update(reason_code="FINITE_EXECUTED_SINGLE_RASTER_WITH_NO_GAP",
                       verified_epoch=str(time.values))
    if scope=="verified_height_snapshot":
        receipt.update(retained_heights_m=[float(level) for level in field.z.values], vertical_datum=datum)
    return receipt
