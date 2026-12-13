"""A registered raster IDW stage can bind its own in-domain target geometry."""
from dataclasses import replace

import numpy as np
import xarray as xr

from ecodata.core.exceptions import SchemaError
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

ROLE = "raster_idw_target_grid"
OP = "raster_task.fusion.idw"
_MAX_DISTANCE_PAIRS = 2_000_000
_MODELED = {"forecast", "simulation", "model_estimate"}


def scoped_idw_context(context):
    approved = context.parameters.get(ROLE)
    if approved is None:
        return context
    from .native_nearest_edk import _identity, _protected
    from .raster_reconstruction_task import _selection_context, _utc_declared

    source, = context.sources
    raw = source.dataset
    # Never implicitly choose one of several dates, or pretend a layer is surface data.
    active = _selection_context(context)
    ds = active.sources[0].dataset
    field = ds.get(context.variable)
    if (not isinstance(approved, xr.Dataset) or approved.data_vars
            or set(approved.coords) not in ({"lat", "lon"}, {"lat", "lon", "time"})
            or approved.attrs.get("crs") != "EPSG:4326" or ds.attrs.get("crs") != "EPSG:4326"
            or field is None or field.dims != ("lat", "lon") or field.dtype.kind not in "fiu"
            or any(name not in field.coords for name in ("lat", "lon", "time"))
            or set(field.coords) != {"lat", "lon", "time"}
            or field.time.dims or field.time.dtype.kind != "M" or np.isnat(field.time.values)
            or not _utc_declared(ds, field)
            or not _identity(raw) or not _identity(approved) or _identity(raw) == _identity(approved)
            or (isinstance(context.parameters.get("target_grid"),xr.Dataset)
                and _identity(approved) == _identity(context.parameters["target_grid"]))
            or field.attrs.get("source_role", ds.attrs.get("source_role")) not in _MODELED
            or _protected(ds.attrs, field.attrs, approved.attrs)
            or not all(field.attrs.get(key) for key in ("physical_variable", "units"))
            or field.size * approved.sizes.get("lat",0) * approved.sizes.get("lon",0) > _MAX_DISTANCE_PAIRS
            or not np.isfinite(field.values).all()
            or context.parameters.get("paired_target")
            or context.parameters.get("station_interpolation_target_grid") is not None or context.observations is not None or context.auxiliaries):
        raise SchemaError("Scoped raster IDW needs a finite UTC model raster and a distinct approved WGS84 geometry-only target without observations")

    if ("time" in approved.coords and (approved.time.dims or approved.time.dtype.kind != "M"
            or not _utc_declared(approved, approved.time) or approved.time.values != field.time.values)):
        raise SchemaError("Scoped raster IDW target UTC differs from the native model raster")

    coords = {}
    for axis, limit in (("lat", 90), ("lon", 180)):
        src, terminal = field[axis], approved[axis]
        if any(vector.dims != (axis,) or vector.dtype.kind not in "fiu" or vector.size < 2
               or not np.isfinite(vector.values).all() or not np.all(np.diff(vector.values) > 0)
               or np.max(np.abs(vector.values)) > limit or np.ptp(vector.values) > 30.
               for vector in (src, terminal)):
            raise SchemaError("Scoped raster IDW needs finite ordered WGS84 lat/lon axes")
        if terminal.values[0] < src.values[0] or terminal.values[-1] > src.values[-1]:
            raise SchemaError("Scoped raster IDW target extends outside the actual model centre footprint")
        coords[f"target_{axis}"] = tuple(terminal.values)
    power = context.parameters.get("power", 2.)
    if type(power) not in (int, float) or not np.isfinite(power) or power <= 0:
        raise SchemaError("Scoped raster IDW needs positive distance power and a bounded work tile")
    return replace(context, **coords, parameters={**context.parameters, "target_grid": approved})


def mark_scoped_result(context, output):
    from .raster_reconstruction_task import _interpolated_centre_support

    if output.report.get("boundary_extended_pixels") != 0:
        raise SchemaError("Scoped raster IDW refuses fabricated boundary values")
    output = _interpolated_centre_support(output, context, point_kernel=True)
    ds = output.data.dataset
    attrs = dict(source_role="model_estimate", ecodata_resource_provenance="model_estimate",
                 areal_support_status=UNVERIFIED_CENTRE_SUPPORT)
    ds.attrs.update(attrs)
    ds[context.variable].attrs.update(attrs)
    report={**output.report,"target_geometry_source":"explicit_scoped_raster_idw_target_grid",
            "used_modeled_centres_not_observations":True}
    if context.parameters.get(_METPY_HANDOFF) is _LIVE_METPY:
        report.update(live_original_measured_metpy_fit_parent=True,
                      raw_measured_fit_shared_with_idw=False)
    return replace(output,report=report)


_METPY = "station.metpy_natural_neighbor"
_METPY_HANDOFF = "_scoped_verified_metpy_model_idw"
_LIVE_METPY = object()


def bind_live_metpy(context, parent):
    """Keep the independently verified measured fitting cohort on A, never on B."""
    params = {k:v for k,v in context.parameters.items() if k != _METPY_HANDOFF}
    local = replace(context, parameters=params)
    genuine = parent.get("algorithm") == _METPY
    if params.get(ROLE) is None:
        if genuine:
            raise SchemaError("Live MetPy-to-raster IDW requires its dedicated independent target geometry")
        return local
    if not genuine:
        refuse_saved_metpy(local, label="Scoped MetPy-to-raster IDW")
        return local
    verified_metpy_fit(local, parent, params[ROLE], label="Scoped MetPy-to-raster IDW")
    return replace(local,observations=None,parameters={**params,_METPY_HANDOFF:_LIVE_METPY})


def refuse_saved_metpy(context, *, label):
    bundle, = context.sources
    ds = bundle.dataset
    last = bundle.history[-1] if bundle.history else None
    if (ds.attrs.get("station_interpolation_origin") == _METPY
            or ds.attrs.get("algorithm_id") == _METPY or last is not None and last.method == _METPY):
        raise SchemaError(f"{label} needs the actual live MetPy parent, not a saved or relabelled artifact")


def verified_metpy_fit(context, parent, approved, *, label):
    """The executor must attest this original same-UTC measured fit."""
    from .gp_observation_interpolation_parent import RECEIPT
    from .gp_pressure_parent import cohort_receipt
    from .native_nearest_edk import _identity
    from .open_source_stations import verified_station_epoch
    from .raster_reconstruction_task import _utc_declared
    import pandas as pd

    bundle, = context.sources
    ds = bundle.dataset
    f = ds.get(context.variable)
    last = bundle.history[-1] if bundle.history else None
    stage = context.parameters.get("target_grid")
    raw = context.observations
    proof = parent.get("report") or {}
    receipt = proof.get(RECEIPT)
    if (last is None or last.method != _METPY or not isinstance(receipt,dict)
            or last.parameters.get(RECEIPT) != receipt or not receipt.get("station_keys")
            or not isinstance(raw,pd.DataFrame) or not _identity(raw) or not isinstance(approved,xr.Dataset)
            or not isinstance(stage,xr.Dataset) or not _identity(stage) or not _identity(approved)
            or _identity(approved) in {_identity(raw),_identity(stage),_identity(ds)}
            or "split" not in raw or not raw.split.eq("train").all()
            or len(raw) != proof.get("training_count") or proof.get("dropped_records") != 0
            or proof.get("outside_station_hull_fraction") != 0. or proof.get("nan_fraction") != 0.
            or proof.get("parent_input_role") != "target_geometry" or proof.get("parent_numeric_values_used") is not False
            or f is None or f.dims != ("lat","lon") or "time" not in f.coords
            or any(axis not in stage.coords or not np.array_equal(f[axis],stage[axis]) for axis in ("lat","lon"))
            or f.time.ndim or not _utc_declared(ds,f) or not np.isfinite(f.values).all()
            or f.attrs.get("temporal_semantics") != "instantaneous" or "time_bounds" in ds
            or f.time.attrs.get("bounds") or f.time.encoding.get("bounds")
            or proof.get("verified_observation_epoch") != str(f.time.values)
            or verified_station_epoch(raw,context) != f.time.values):
        raise SchemaError(f"{label} needs complete actual same-UTC measured fit and independently approved geometry")
    fit = cohort_receipt(context,raw)
    if (fit["source_fingerprint"] != receipt.get("source_fingerprint")
            or fit["station_keys"] != receipt.get("station_keys")):
        raise SchemaError(f"{label} must trace back to the original measured fitting cohort")
    return ds, f, stage
