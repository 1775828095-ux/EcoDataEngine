"""An actual verified snapshot is already the only exactly requested label."""
import re
import numpy as np
import pandas as pd


def same_rf_snapshot_geometry(context, dataset, time):
    """A temporal/no-gap skip cannot change the original executed RF grid."""
    from .native_nearest_edk import _protected
    from .raster_reconstruction_task import _utc_declared
    from xarray import Dataset

    for axis, requested in (("lat",context.target_lat),("lon",context.target_lon)):
        if requested is not None and not np.array_equal(dataset[axis],requested):
            return False
    target=context.parameters.get("target_grid")
    if target is None:
        return True
    if (not isinstance(target,Dataset) or target.attrs.get("crs")!=dataset.attrs.get("crs")
            or _protected(target.attrs) or target.data_vars
            or set(target.coords) not in ({"lat","lon"},{"lat","lon","time"})
            or any(target[axis].dims!=(axis,) or not np.array_equal(target[axis],dataset[axis])
                   for axis in ("lat","lon"))):
        return False
    return ("time" not in target.coords or
            target.time.ndim==0 and target.time.dtype.kind=="M" and
            target.time.values==time.values and _utc_declared(target,target.time))


def already_exact(context, parent, report, *, method="nearest"):
    from .raster_reconstruction_task import _utc_declared
    from .unchanged_time_support import _matches_time_coordinate

    if method in {"nearest","linear"} and parent=="station.pykrige_ordinary3d":
        return _keeps_all_original_ordinary_heights(context,report,method=method)
    if method in {"nearest","linear"} and parent=="fusion.quality_aware":
        from dataclasses import replace
        from .bridges import ExactTimeWindowBridge

        evidence=ExactTimeWindowBridge().already_selected_snapshot(
            replace(context,parameters=dict(context.parameters,timestamps=context.parameters.get("raster_target_times"))),
            parent=parent)
        if evidence is None:
            return None
        return dict(evidence,parent_operation=parent,reason_code=f"RASTER_{method.upper()}_ALREADY_AT_VERIFIED_QUALITY_UTC")
    reviewed = {"raster_task.spatial.nearest","raster_task.station.metpy_linear"}
    if method == "nearest":
        reviewed |= {"fusion.gp_residual", "station.pykrige_ordinary", "fusion.idw", "raster_task.nonnegative", "station.pykrige_universal", "raster_task.spatial.bilinear", "station.metpy_natural_neighbor", "raster_task.coarse_consistency", "raster_task.station.pykrige_ordinary", "station.metpy_barnes", "station.metpy_cressman", "station.pykrige_regression", "fusion.kriging_edk", "fusion.station_rf_background", "fusion.station_rf_weather", "fusion.station_rf_joint"}
    elif method == "linear":
        reviewed |= {"station.pykrige_regression","raster_task.spatial.xarray_cubic","raster_task.coarse_consistency","bias.station_affine",
                     "station.pykrige_ordinary","raster_task.fusion.idw","station.metpy_barnes", "station.pykrige_universal", "fusion.station_rf_weather", "fusion.station_rf_joint","fusion.station_rf_background"}
    if (len(context.sources) != 1 or context.semantic_type != "continuous" or parent not in reviewed):
        return None
    bundle = context.sources[0]
    ds = bundle.dataset
    field = ds.get(context.variable)
    if (field is None or field.dims != ("lat","lon") or min(field.shape) < 2 or field.size > 2_000_000
            or any(not field.attrs.get(key) for key in ("physical_variable", "units"))
            or ds.attrs.get("crs") != "EPSG:4326" or "time" not in field.coords
            or not np.isfinite(field.values).all()):
        return None
    for axis, limit in (("lat", 90), ("lon", 180)):
        c = field.coords.get(axis)
        if (c is None or c.dims != (axis,) or c.dtype.kind not in "fiu"
                or not np.isfinite(c).all() or float(abs(c).max()) > limit
                or not np.all(np.diff(c.values)>0)):
            return None
    source_time = field.time
    if (source_time.dims or source_time.dtype.kind != "M" or np.isnat(source_time.values)
            or not _utc_declared(ds, field)):
        return None
    semantics = field.attrs.get("temporal_semantics")
    key = source_time.attrs.get("bounds") or source_time.encoding.get("bounds")
    if parent in {"raster_task.spatial.nearest","raster_task.spatial.xarray_cubic","raster_task.spatial.bilinear"}:
        if (report.get("upstream") != parent.removeprefix("raster_task.") or report.get("boundary_extended_pixels") != 0
                or semantics not in {"mean", "interval_mean", "accumulation", "interval_total"}
                or key not in ds or not _matches_time_coordinate(source_time, ds[key])):
            return None
    elif parent in {"raster_task.fusion.idw","raster_task.station.pykrige_ordinary","raster_task.station.metpy_linear"}:
        if (report.get("upstream") != parent.removeprefix("raster_task.") or report.get("exact_singleton_snapshot") is not True
                or report.get("boundary_extended_pixels") != 0
                or semantics not in {"mean", "interval_mean", "accumulation", "interval_total"}
                or not key or key not in ds or not _matches_time_coordinate(source_time,ds[key])):
            return None
    elif parent == "raster_task.nonnegative":
        if (context.model_constraints.get("nonnegative") is not True
                or type(report.get("negative_projection_count")) is not int or report["negative_projection_count"]<1
                or bool((field<0).any()) or semantics not in {"mean","interval_mean","accumulation","interval_total"}
                or key not in ds or not _matches_time_coordinate(source_time,ds[key])):
            return None
    elif parent == "raster_task.coarse_consistency":
        from ecodata.spatial.regridding import uses_unverified_centre_support

        residual=report.get("coarse_max_abs_error")
        if (report.get("solver")!="OSQP" or report.get("solver_status") not in {"optimal","optimal_inaccurate"}
                or not isinstance(residual,(float,int)) or not 0<=residual<=1e-5
                or field.attrs.get("spatial_semantics") not in {"cell_mean","flux"}
                or uses_unverified_centre_support(ds,context.variable)
                or semantics not in {"mean","interval_mean","accumulation","interval_total"}
                or not key or key not in ds or not _matches_time_coordinate(source_time,ds[key])):
            return None
    elif parent in {"fusion.station_rf_background", "fusion.station_rf_weather", "fusion.station_rf_joint"}:
        from .native_nearest_edk import _protected
        from .station_rf_native_roles import CLOCK, _is_surface

        event=bundle.history[-1] if bundle.history else None
        if (event is None or event.method!=parent or not _is_surface(ds,field)
                or field.attrs.get("source_role")!="model_estimate" or field.attrs.get("spatial_semantics")!="grid_estimate"
                or _protected(ds.attrs,field.attrs) or report.get(CLOCK)!=str(source_time.values)
                or event.parameters.get(CLOCK)!=str(source_time.values)
                or report.get("verified_distinct_same_utc_model_covariates") is not True
                or event.parameters.get("verified_distinct_same_utc_model_covariates") is not True
                or report.get("estimated_at_grid_centres_not_measured") is not True
                or event.parameters.get("estimated_at_grid_centres_not_measured") is not True
                or not same_rf_snapshot_geometry(context,ds,source_time)):
            return None
    elif parent == "fusion.kriging_edk":
        event = bundle.history[-1] if bundle.history else None
        if (event is None or event.method != parent or ds.attrs.get("fusion_method")!="external_drift_kriging"
                or ds.attrs.get("source_role")!="model_estimate"
                or report.get("parent_numeric_values_used") is not True
                or report.get("actual_verified_interior_drift") not in {"linear","cubic"}
                or event.parameters.get("measured_epoch")!=str(source_time.values)
                or report.get("measured_epoch")!=str(source_time.values)
                or semantics!="instantaneous" or key or "time_bounds" in ds):
            return None
    else:
        verified_key = ("verified_observation_epoch" if parent in {"station.pykrige_ordinary","station.pykrige_regression","station.pykrige_universal","fusion.idw","station.metpy_natural_neighbor","station.metpy_barnes","station.metpy_cressman"}
                        else "verified_station_affine_utc" if parent=="bias.station_affine" else "verified_native_utc_gp_epoch")
        if (report.get(verified_key) != str(source_time.values) or semantics != "instantaneous"
                or key or "time_bounds" in ds):
            return None
    targets = context.parameters.get("raster_target_times")
    if (not isinstance(targets,(list,tuple)) or len(targets)!=1 or not isinstance(targets[0],str)
            or not re.search(r"[T ]\d{2}:\d{2}",targets[0])):
        return None
    try:
        wanted = pd.Timestamp(targets[0])
    except (ValueError,TypeError,OverflowError):
        return None
    if wanted.tz is not None or wanted != pd.Timestamp(source_time.values):
        return None
    return dict(status="SKIPPED_NO_NEW_INFORMATION", executed=False, preserved_source_index=0,
        reason="The actual verified snapshot already holds the only explicitly requested UTC raster label",
        reason_code=f"RASTER_{method.upper()}_ALREADY_AT_VERIFIED_SINGLE_UTC", preserved_original_interval=bool(key),
        retained_values=int(field.size), supplied_label=str(wanted), parent_operation=parent)



def _keeps_all_original_ordinary_heights(context,report,*,method):
    """The exact same verified UTC request leaves all physical metre levels untouched."""
    from dataclasses import replace
    from .bridges import ExactTimeWindowBridge

    if len(context.sources)!=1 or context.semantic_type!="continuous":
        return None
    ds=context.sources[0].dataset
    field=ds.get(context.variable)
    if (field is None or field.dims!=("z","lat","lon") or not field.size or field.size>2_000_000
            or any(not field.attrs.get(key) for key in ("physical_variable","units"))
            or ds.attrs.get("crs")!="EPSG:4326" or "time" not in field.coords or field.time.ndim!=0
            or field.attrs.get("temporal_semantics")!="instantaneous" or "time_bounds" in ds
            or field.time.attrs.get("bounds") or field.time.encoding.get("bounds")
            or report.get("verified_observation_epoch")!=str(field.time.values)):
        return None
    labels=context.parameters.get("raster_target_times")
    if (not isinstance(labels,(list,tuple)) or len(labels)!=1 or not isinstance(labels[0],str)
            or not re.search(r"[T ]\d{2}:\d{2}",labels[0])):
        return None
    bridge=ExactTimeWindowBridge()
    evidence=bridge.already_selected_snapshot(replace(context,parameters=dict(context.parameters,timestamps=labels)),
                                              parent="station.pykrige_ordinary3d")
    if evidence is None:
        return None
    return dict(evidence,reason_code=f"RASTER_{method.upper()}_ALREADY_AT_VERIFIED_ORDINARY3D_UTC",
                reason="The actual verified Ordinary3D output already holds the only requested UTC instant; keep every metre level",
                parent_operation="station.pykrige_ordinary3d")
