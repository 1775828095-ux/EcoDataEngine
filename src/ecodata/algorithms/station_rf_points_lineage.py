"""Measured stations→native interpolation→a genuinely separate forest cohort."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr
from ecodata.core.exceptions import SchemaError
from .gp_pressure_parent import cohort_receipt
from .native_nearest_edk import _identity, _protected, _ROLE_LABELS
from .raster_reconstruction_task import _utc_declared
from .station_rf_edk_epoch import _fingerprint
from .workflow_station_ports import MEASURED

POINTS = "bridge.points_to_grid"
KEY = "_executor_native_measured_point_grid_before_station_forest"
PROOF = "_actual_original_point_grid_cohort"
COLUMNS = {"station_id","latitude","longitude","variable","split","qc_flag","unit"}


def original_point_fit(context, source, field, method):
    """Attest only actual measured scalar-clock points and positive in-hull weights."""
    from .bridges import PointsToGridBridge
    from .station_rf_model_feature import _checked_raw_station

    source_key=field.attrs.get("source_role",source.attrs.get("source_role"))
    t=field.coords.get("time")
    target=context.sources[1].dataset if len(context.sources)==2 else None
    columns=COLUMNS | (set(_ROLE_LABELS) & set(source.variables))
    if (len(context.sources) not in {1,2} or context.validation_reference is not None or context.auxiliaries
            or method not in {"linear","idw"} or field.dims!=("point",)
            or not 4<=field.size<=250 or not COLUMNS<=set(source.variables)
            or any(source[n].dims!=("point",) for n in columns)
            or source.attrs.get("crs")!="EPSG:4326" or source_key not in MEASURED
            or not _identity(source) or _protected(source.attrs,field.attrs,*(source[n].attrs for n in columns))
            or not field.attrs.get("units") or not field.attrs.get("physical_variable")
            or set(field.coords)-{"time","point","latitude","longitude"}
            or {"z","height","pressure","pressure_unit","elevation_unit","time_bounds","time_bnds"} & set(source.variables)
            or field.attrs.get("temporal_semantics")!="instantaneous" or not _utc_declared(source,field)
            or t is None or t.dims or t.dtype.kind!="M" or np.isnat(t.values)
            or t.attrs.get("bounds") or t.encoding.get("bounds")
            or context.parameters.get("target_crs","EPSG:4326")!="EPSG:4326"
            or (target is not None and (target.attrs.get("crs")!="EPSG:4326" or
                                        _protected(target.attrs) or "time" in target.coords))):
        raise SchemaError("Forest point interpolation needs actual original measured surface points on one UTC, not protected or relabelled data")
    raw=pd.DataFrame({n:source[n].values for n in columns})
    raw["value"]=field.values
    raw["time"]=pd.Timestamp(t.values,tz="UTC")
    raw.attrs.update(source.attrs)
    if not _checked_raw_station(raw,field) or not np.isfinite(field.values).all():
        raise SchemaError("Forest point interpolation requires every original measured row to be valid train-only and of the same quantity")
    PointsToGridBridge()._require_level_footprint(context,source,"Forest measured point")
    proof=cohort_receipt(replace(context,observations=raw,parameters={**context.parameters,"observation_crs":"EPSG:4326"}),raw)
    return dict(**proof,epoch=str(t.values))


def bind_points_to_forest(context, station, weather=None, *, joint=False):
    """Reject detached/aliased observations even if their values match numerically."""
    from .station_rf_model_feature import _checked_raw_station
    from .station_rf_native_roles import _is_surface

    bundle,=context.sources
    ds=bundle.dataset
    f=ds.get(context.variable)
    record=bundle.history[-1] if bundle.history else None
    proof=record.parameters.get(PROOF) if record and record.method==POINTS else None
    if (not isinstance(proof,dict) or not proof.get("station_keys") or not proof.get("source_fingerprint")
            or f is None or not _is_surface(ds,f) or proof.get("epoch")!=str(f.time.values)
            or f.attrs.get("spatial_semantics")!="grid_estimate" or f.attrs.get("source_role")!="model_estimate"
            or not _checked_raw_station(station,f) or _identity(station)==_identity(ds) or context.auxiliaries):
        raise SchemaError("Forest point-grid branch requires actual modeled centers and a separate exact original station network")
    ready=replace(context,observations=station)
    after=cohort_receipt(ready,station)
    if after["source_fingerprint"]==proof["source_fingerprint"] or set(after["station_keys"])&set(proof["station_keys"]):
        raise SchemaError("Forest measured point-grid and downstream original stations must have disjoint sites and raw sources")
    if not joint:
        return ready
    if not isinstance(weather,xr.Dataset) or not _identity(weather) or _identity(weather) in {_identity(ds),_identity(station)} or _fingerprint(weather)==proof["source_fingerprint"]:
        raise SchemaError("Forest point-grid needs an independently identified current weather product")
    return replace(ready,auxiliaries=(weather,))
