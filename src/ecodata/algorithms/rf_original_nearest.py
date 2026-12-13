"""Actual interior native UTC modeled donors for an independent station RF."""
import numpy as np
import pandas as pd
from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _identity, _protected, _PROTECTED, _ROLE_LABELS
from .raster_reconstruction_task import _utc_declared

A="temporal.raster_nearest"
LINEAR="temporal.raster_linear"
PRODUCERS=frozenset({A,LINEAR})
B="fusion.station_rf_joint"
BACK="fusion.station_rf_background"
KEY="_original_native_nearest_rf_candidate"
ROOT="_original_native_nearest_rf_root"


def recipe(raw,field,targets,*,linear=False):
    label="Native station RF linear predictor" if linear else "Joint RF nearest predictor"
    times=field.coords.get("time")
    if (not _identity(raw) or _protected(raw.attrs,field.attrs)
            or raw.attrs.get("source_role") not in {"simulation","forecast","model_estimate"}
            or raw.attrs.get("crs")!="EPSG:4326" or field.attrs.get("spatial_semantics")!="grid_estimate"
            or field.attrs.get("temporal_semantics")!="instantaneous" or not field.attrs.get("physical_variable")
            or not field.attrs.get("units") or field.dims!=("time","lat","lon")
            or times is None or times.dtype.kind!="M" or not _utc_declared(raw,field)
            or times.attrs.get("bounds") or times.encoding.get("bounds")
            or {"time_bounds","time_bnds"}&set(raw.variables)
            or len(times)<3 or len(times)>128 or field.size>131072
            or not isinstance(targets,(tuple,list)) or len(targets)!=1):
        raise SchemaError(label+" needs original protected-free native instantaneous UTC model and one real interior request")
    for k in _ROLE_LABELS:
        if k in raw and (raw[k].size>131072 or np.isin(np.char.lower(np.char.strip(
                raw[k].values.astype(str))),list(_PROTECTED)).any()):
            raise SchemaError(label+" cannot read protected original model rows")
    clock=pd.DatetimeIndex(times.values)
    want=pd.DatetimeIndex(targets)
    if (clock.hasnans or not clock.is_unique or not clock.is_monotonic_increasing
            or not np.all(np.diff(clock.values)==np.timedelta64(1,"h"))
            or want.hasnans or want.tz is not None or want[0] in clock
            or not clock[0]<want[0]<clock[-1]):
        raise SchemaError(label+" requires one new bracketed UTC actual hour; no exact or endpoint extrapolation")
    k=clock.searchsorted(want[0]);left=want[0]-clock[k-1];right=clock[k]-want[0]
    if not linear and left==right:
        raise SchemaError(label+" refuses ambiguous nearest donor at exact mid-point")
    if not np.isfinite(field.values).all():
        raise SchemaError(label+" needs true finite original anchors; do not bridge a missing raster")
    if linear:
        return (k-1,k,float(left/(left+right))),want[0].to_datetime64()
    return (k-1 if left<right else k),want[0].to_datetime64()


def values(field,donors):
    a,b,w=donors
    return field.values[a]*(1.-w)+field.values[b]*w


def bracket(field,donors):
    a,b,w=donors
    return dict(left=str(field.time.values[a]),right=str(field.time.values[b]),right_weight=w)


def bracketed_plane(context, *, role="Joint RF"):
    from .station_rf_selected_model import _checked_plane

    raw=context.parameters.get(ROOT)
    bundle,=context.sources;ds=bundle.dataset;v=context.variable
    if raw is None or v not in raw or not bundle.history or bundle.history[-1].method!=LINEAR:
        raise SchemaError(role+" linear predictor requires the actual live native bracketed operator")
    field=ds.get(v);native=raw[v]
    donors,wanted=recipe(raw,native,context.parameters.get("raster_target_times"),linear=True)
    witness=bracket(native,donors)
    if (field is None or field.dims!=native.dims or field.sizes["time"]!=1
            or field.time.values[0]!=wanted or _identity(ds)!=_identity(raw)
            or bundle.history[-1].parameters.get("verified_native_RF_linear_UTC_bracket")!=witness
            or ds.attrs.get("crs")!=raw.attrs.get("crs") or _protected(ds.attrs,field.attrs)
            or field.attrs.get("spatial_semantics")!="grid_estimate"
            or tuple(field.attrs.get(x) for x in ("units","physical_variable"))!=tuple(native.attrs.get(x) for x in ("units","physical_variable"))
            or not all(np.array_equal(field[axis],native[axis]) for axis in ("lat","lon"))
            or not np.allclose(field.values[0],values(native,donors),rtol=0.,atol=1.e-10)):
        raise SchemaError(role+" linear predictor needs actual native brackets and their computed value, not an offline stand-in")
    return _checked_plane(context),witness


def source_plane(context):
    from .station_rf_selected_model import _checked_plane

    raw=context.parameters.get(ROOT)
    bundle,=context.sources
    ds=bundle.dataset
    v=context.variable
    if raw is None or v not in raw or not bundle.history or bundle.history[-1].method!=A:
        raise SchemaError("Joint RF needs live original raster-nearest forward evidence, not an offline stand-in")
    field=ds.get(v);native=raw[v]
    k,want=recipe(raw,native,context.parameters.get("raster_target_times"))
    if (field is None or field.dims!=native.dims or field.sizes["time"]!=1
            or field.time.values[0]!=want or _identity(ds)!=_identity(raw)
            or bundle.history[-1].parameters.get("verified_native_RF_original_UTC_donor")!=str(native.time.values[k])
            or ds.attrs.get("crs")!=raw.attrs.get("crs") or _protected(ds.attrs,field.attrs)
            or field.attrs.get("spatial_semantics")!="grid_estimate"
            or tuple(field.attrs.get(x) for x in ("units","physical_variable"))!=tuple(native.attrs.get(x) for x in ("units","physical_variable"))
            or not all(np.array_equal(field[axis],native[axis]) for axis in ("lat","lon"))
            or not np.array_equal(field.values[0],native.values[k])):
        raise SchemaError("Joint RF nearest predictor values and metadata must be the exact earlier/later proven native donor")
    return _checked_plane(context),str(native.time.values[k])
