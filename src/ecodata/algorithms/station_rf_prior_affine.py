"""Verified strictly earlier ordinary linear calibration feeding a live forest feature."""
import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _identity, _protected
from .raster_reconstruction_task import _utc_declared, _selection_context
from .station_rf_edk_epoch import _fingerprint
from .workflow_station_ports import MEASURED

A="bias.prior_series_affine"
KEY="_verified_joint_before_actual_prior_affine"
RECEIPT="verified_joint_native_same_grid_prior_affine"


def attest(context,source,state):
    if context.parameters.get(KEY) is not True:
        return {}
    resources=context.parameters.get("prior_resources",{})
    history=resources.get("historical_simulation")
    reference=resources.get("training_reference")
    v=context.variable
    f=source.get(v)
    if (f is None or f.dims!=("time","lat","lon") or f.sizes["time"]!=1 or f.size>4096
            or f.time.dtype.kind!="M" or np.isnat(f.time.values).any() or not _utc_declared(source,f)
            or f.attrs.get("temporal_semantics")!="instantaneous" or f.attrs.get("spatial_semantics")!="grid_estimate"
            or f.time.attrs.get("bounds") or f.time.encoding.get("bounds") or "time_bounds" in source
            or not _identity(source) or _protected(source.attrs,f.attrs)
            or source.attrs.get("crs")!="EPSG:4326" or source.attrs.get("source_role") not in {"simulation","forecast","model_estimate"}
            or not all(isinstance(x,xr.Dataset) and v in x for x in (history,reference))
            or _identity(history)!=_identity(source) or not _identity(reference) or _identity(reference)==_identity(source)
            or reference.attrs.get("source_role") not in MEASURED
            or any(_protected(d.attrs,d[v].attrs) or d.attrs.get("split")!="train"
                or any(name in d for name in ("split","partition","validation_role","time_bounds","time_bnds")) for d in (history,reference))
            or (context.parameters.get("_background_affine_prior_scope") is True and (
                history.attrs.get("source_role") not in {"simulation","historical_simulation","forecast","model_estimate"}
                or state.attrs.get("unit")!=f.attrs.get("units")
                or {"split","partition","validation_role","time_bounds","time_bnds"}&set(source.variables)))
            or state.attrs.get("state_update_mode") or not state.attrs.get("calibration_source_id")
            or state.attrs["calibration_source_id"].strip().casefold()!=_identity(source)):
        raise SchemaError("Joint forest requires an actual strictly earlier independent matched native affine calibration, never opaque or concurrent state")
    for d in (history,reference):
        h=d[v]
        if (h.dims!=f.dims or h.size>65_536 or h.sizes["time"]<20
                or h.time.dtype.kind!="M" or not _utc_declared(d,h) or d.attrs.get("crs")!=source.attrs["crs"]
                or h.time.attrs.get("bounds") or h.time.encoding.get("bounds")
                or any(not f.attrs.get(k) or h.attrs.get(k)!=f.attrs.get(k)
                       for k in ("units","physical_variable","temporal_semantics","spatial_semantics"))
                or any(not np.array_equal(h[ax],f[ax]) for ax in ("lat","lon"))):
            raise SchemaError("Joint forest earlier affine archives must retain the same actual native geometry, physical unit and instantaneous UTC")
    early=pd.DatetimeIndex(history.time.values)
    if (early.hasnans or not early.is_unique or not early.is_monotonic_increasing
            or not np.array_equal(history.time,reference.time)
            or pd.Timestamp(state.attrs.get("training_end"))!=early[-1] or early[-1]>=pd.Timestamp(f.time.values[0])):
        raise SchemaError("Joint forest earlier affine state must use exactly paired earlier independent UTC data, never current or held rows")
    x,y=(z[v].values.ravel() for z in (history,reference))
    if not np.isfinite(x).all() or not np.isfinite(y).all() or np.std(x)<1e-9:
        raise SchemaError("Joint forest needs finite independent matched earlier affine numbers on the frozen footprint")
    compared=np.asarray([float(state[n]) for n in ("affine_slope","affine_intercept")])
    if compared[0]<=0 or not np.allclose(compared,np.polyfit(x,y,1),atol=1e-10,rtol=1e-10):
        raise SchemaError("Joint forest earlier affine coefficients do not match the actual independent measured/model archive")
    return {RECEIPT:dict(model=_fingerprint(source),reference=_fingerprint(reference),
                        time=str(f.time.values[0]),earlier_pairs=int(len(early)))}


def plane(context, *, background=False):
    bundle,=context.sources
    f=bundle.dataset.get(context.variable)
    record=bundle.history[-1] if bundle.history else None
    info=record.parameters.get(RECEIPT) if record and record.method==A else None
    station=_fingerprint(context.observations)
    weather=_fingerprint(context.auxiliaries[0]) if len(context.auxiliaries)==1 else None
    if (not info or f is None or f.dims!=("time","lat","lon") or f.sizes["time"]!=1
            or info["time"]!=str(f.time.values[0]) or info["model"]!=_fingerprint(bundle.dataset)
            or not station or len({info["model"],info["reference"],station})!=3
            or (bool(context.auxiliaries) if background else (
                not weather or weather in {info["model"],info["reference"],station}))
            or bundle.dataset.attrs.get("calibration_signature")!="prior_series_affine"):
        raise SchemaError("Forest requires the live earlier affine and genuinely independent original current fitting resources")
    return _selection_context(context)
