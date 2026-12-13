"""Preserve the actual fixed station and independent historical cutoff in reviewed KNN edges."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _identity, _protected, _PROTECTED, _ROLE_LABELS
from .raster_reconstruction_task import _utc_declared
from .station_series import _hourly_definition, _intervals, _regular_times, _same_station, _station_location

ALIASES=frozenset({"temporal.semantic","temporal.semantic_resample"})
SELECT="bridge.select_time"
KNN="baseline.temporal_calendar_knn"
A_STAGE="_executor_original_hourly_mean_before_calendar_knn"
ROOT="_executor_calendar_knn_original_application_root"
CERT="verified_fixed_site_hourly_mean"


def _point(source,var):
    field=source.get(var)
    return (field is not None and field.dims==("time",)
            and field.attrs.get("spatial_semantics")=="point"
            and source.attrs.get("source_role") in {"simulation","forecast","model_estimate"})


def _role_values(source,field):
    if (_protected(source.attrs,field.attrs,source.time.attrs)
            or any(source[k].dims not in ((),("time",)) or source[k].size>4096
                   or np.isin(np.char.lower(np.char.strip(source[k].values.astype(str))),list(_PROTECTED)).any()
                   for k in _ROLE_LABELS if k in source)):
        raise SchemaError("Calendar station input cannot include protected evaluation roles")


def _original(context,source):
    f=source[context.variable]
    if ("time" not in f.coords or source.attrs.get("crs")!="EPSG:4326" or not _identity(source)
            or not all(a in f.coords and f[a].dims==() for a in ("lat","lon"))
            or not _utc_declared(source,f) or f.dtype.kind not in "iuf" or not 2<=f.size<=4096
            or not all(f.attrs.get(k) for k in ("physical_variable","physical_definition","units"))):
        raise SchemaError("Calendar KNN handoff requires an identified fixed WGS84 site and actual UTC application values")
    _role_values(source,f)
    return f,_station_location(source,context.variable)


def before_mean(context):
    """Limit the new producer scope to changing complete 15/30-minute native means to hours."""
    from ecodata.temporal.semantic import normalize_frequency

    source=context.sources[0].dataset
    f=source.get(context.variable)
    if (not _point(source,context.variable) or f.attrs.get("temporal_semantics")!="interval_mean"
            or not context.parameters.get("target_time_frequency")
            or normalize_frequency(context.parameters["target_time_frequency"])!="1h"
            or "time" not in f.coords or f.sizes["time"]<2):
        return None
    if f.time.dtype.kind!="M":
        raise SchemaError("Calendar KNN handoff requires an explicit UTC datetime axis")
    raw_step=np.diff(f.time.values)
    if np.all(raw_step==np.timedelta64(1,"h")):
        return None  # Already-hourly semantics outside this scoped numeric aggregation.
    step=next((np.timedelta64(m,"m") for m in (15,30) if np.all(raw_step==np.timedelta64(m,"m"))),None)
    if step is None:
        raise SchemaError("Calendar KNN needs complete original 15 or 30 minute interval means to aggregate")
    f,site=_original(context,source)
    time=_regular_times(source,f,step)
    _,bound,_=_intervals(source,time,step,required=True)
    if (bound.values[0,0]!=bound.values[0,0].astype("datetime64[h]")
            or bound.values[-1,1]!=bound.values[-1,1].astype("datetime64[h]")
            or np.isinf(f.values).any()):
        raise SchemaError("Calendar KNN hourly means require whole original UTC hours without invented interval edges")
    width=int(np.timedelta64(1,"h")/step)
    truth=np.asarray(f.values,dtype=float).reshape(-1,width).mean(axis=1)
    expected_bounds=np.column_stack([bound.values[::width,0],bound.values[width-1::width,1]])
    return truth,expected_bounds,site


def finish_mean(context,result,proof):
    truth,bounds,site=proof
    raw=context.sources[0].dataset
    src=raw[context.variable]
    ds=result.data.dataset
    f=ds[context.variable]
    if (f.dims!=("time",) or "time_bounds" not in ds or not np.array_equal(ds.time_bounds,bounds)
            or not np.array_equal(f.time,bounds[:,1]) or not _utc_declared(ds,f)
            or any(f.attrs.get(k)!=src.attrs.get(k) for k in ("physical_variable","physical_definition","units","temporal_semantics"))
            or not np.allclose(f.values,truth,equal_nan=True,rtol=0,atol=1.e-9)):
        raise SchemaError("Actual hourly station aggregation lost verified UTC support or differs from complete physical source intervals")
    ds=ds.assign_coords(lat=src.lat,lon=src.lon)
    ds.time.encoding["units"]=ds.time_bounds.encoding["units"]="seconds since 2000-01-01"
    _same_station(_station_location(ds,context.variable),site)
    if _identity(ds)!=_identity(raw):
        raise SchemaError("Hourly station aggregation lost its original application identity")
    last=result.data.history[-1]
    meta=dict(site=site["entity_id"],verified_source_id=site["source_id"],hours=len(bounds),
              earliest_original_application_utc=str(bounds[0,0]),physical_station_copied_not_invented=True,
              aggregation_consumes_native_subhour_application_values=True)
    return replace(result,data=replace(result.data,dataset=ds,history=(*result.data.history[:-1],
                       replace(last,parameters={**last.parameters,CERT:meta}))),
                   report={**result.report,CERT:meta})


def bind_history(context,source,parent):
    """Scope prior fitting to the earliest original application, not its later A output."""
    algo=parent.get("algorithm")
    if algo not in ALIASES|{SELECT} or not _point(source,context.variable):
        return context
    params=dict(context.parameters)
    ref=(params.get("prior_resources") or {}).get("training_reference")
    if ref is None:
        ref=params.get("training_reference")
    if not isinstance(ref,xr.Dataset) or not params.get("allow_training"):
        # Do not turn a separate, already-authorized fitted state dependency
        # into a new training grant. This scope guards raw ref fits only.
        return context
    proof=(parent.get("report") or {}).get(CERT)
    if algo!=SELECT and proof is None:
        return context  # Existing instantaneous/already-hourly paths remain unchanged.
    raw,site=_original(context,source)
    bundle,=context.sources
    active=bundle.dataset
    f=active[context.variable]
    event=bundle.history[-1] if bundle.history else None
    if algo==SELECT:
        if (event is None or event.method!=SELECT or event.parameters.get("interpolated") is not False
                or (parent.get("report") or {}).get("interpolated") is not False):
            raise SchemaError("Calendar KNN needs the actual exact application selection")
        clocks=_regular_times(source,raw,np.timedelta64(1,"h"))
        if not np.isin(f.time.values,clocks).all() or not _utc_declared(active,f):
            raise SchemaError("Calendar KNN selected dates must come from the verified original application")
        _,bounds,_=_hourly_definition(source,raw,clocks)
        start=bounds.values[0,0] if bounds is not None else clocks[0]
    else:
        if event is None or event.parameters.get(CERT)!=proof:
            raise SchemaError("Calendar KNN requires the actual current hourly station result")
        start=proof["earliest_original_application_utc"]
    _same_station(_station_location(active,context.variable),site)
    if _identity(active)!=_identity(source) or not _identity(ref) or _identity(ref)==_identity(source):
        raise SchemaError("Calendar KNN needs an independent earlier measured file, not the current application")
    earliest=pd.Timestamp(start)
    if (pre:=params.get("station_history_application_start")) is not None:
        earliest=min(earliest,pd.Timestamp(pre))
    params["station_history_application_start"]=earliest.isoformat()
    # Existing prepare_station_history fits only the independently retained
    # reference and performs its station, physical definition and phase checks.
    return replace(context,parameters=params)
