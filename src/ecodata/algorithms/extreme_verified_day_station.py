"""Feed actual independent daily lines to MetPy; retain precisely one 24-hour interval."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle
from .barnes_verified_calendar_residual import _measured
from .native_nearest_edk import _identity,_protected,_PROTECTED

A="bias.xsdba_extreme"
B="station.metpy_linear"
RESOURCE="extreme_original_independent_daily_observations"
KEY="_executor_extreme_original_day_station_stage"


def stages(records,ctx):
    if ctx.parameters.get(RESOURCE) is None:
        return {}
    out={}
    for k,b in records.items():
        if b["operation"]!=B or len(b["parents"])!=1:
            continue
        a=records[b["parents"][0]]
        if a["operation"]==A and len(a["parents"])==1 and records[a["parents"][0]]["operation"]=="source":
            out[k]=int(records[a["parents"][0]]["parameters"]["source"][6:])
    if not out:
        raise SchemaError("Extreme measured daily residual requires actual live per-centre corrected history, not a detached interpreted archive")
    return out


def qualify(ctx,source,parent):
    d=ctx.sources[0];live=d.dataset;var=ctx.variable
    f=live.get(var);o=source.get(var)
    report=parent.get("report") or {}; event=d.history[-1] if d.history else None
    p=ctx.parameters; target=p.get("target_grid")
    raw=p.get(RESOURCE)
    past=p.get("prior_resources") or {}
    earlier=past.get("training_reference")
    if (not event or event.method!=A or event.parameters!=report or parent.get("algorithm")!=A
            or report.get("verified_original_earlier_per_centre_extremes") is not True
            or report.get("training_application_overlap")!=0 or report.get("test_used_for_fitting") is not False
            or not isinstance(earlier,xr.Dataset) or not _identity(earlier) or _identity(earlier)==_identity(source)
            or not isinstance(raw,pd.DataFrame) or "time" not in raw
            or _identity(raw) in {_identity(source),_identity(earlier)}
            or f is None or o is None or f.dims!=("time","lat","lon") or o.dims!=f.dims
            or not (f.time.size>=365 and f.sizes["lat"]*f.sizes["lon"]<=16)
            or report.get("application_samples")!=len(f.time) or report.get("training_samples",0)<365
            or pd.Timestamp(report.get("training_end"))>=pd.Timestamp(f.time.values[0])
            or not _identity(live) or _identity(live)!=_identity(source)
            or source.attrs.get("crs")!="EPSG:4326" or source.attrs.get("time_basis")!="UTC"
            or not np.isfinite(f).all() or _protected(source.attrs,o.attrs,live.attrs,f.attrs)
            or o.attrs.get("temporal_semantics")!="interval_mean" or f.attrs.get("temporal_semantics")!="interval_mean"
            or f.attrs.get("units")!="K" or o.attrs.get("units")!="K" or f.attrs.get("physical_variable")!="air_temperature"
            or ctx.observations is not None or ctx.auxiliaries or ctx.validation_reference is not None
            or any(not np.array_equal(o[k],f[k]) for k in ("lat","lon","time"))
            or not isinstance(target,xr.Dataset) or target.data_vars or set(target.coords)!={"lat","lon"}
            or _protected(target.attrs,*(g.attrs for g in target.coords.values()))
            or str(target.attrs.get("dataset_split","")).strip().casefold() in _PROTECTED
            or str(target.attrs.get("protected","")).strip().casefold() in {"1","true","yes"}
            or target.attrs.get("source_role")!="target_geometry"
            or p.get("require_uncertainty") or ctx.model_constraints.get("require_uncertainty")):
        raise SchemaError("Extreme to Linear needs its genuine live earlier independent fit and separate original same-interval observations, not an archive or an instantaneous substitute")
    basis=live.time.attrs.get("bounds") or live.time.encoding.get("bounds")
    initial=source.time.attrs.get("bounds") or source.time.encoding.get("bounds")
    if (not basis or basis not in live or not initial or initial not in source
            or not np.array_equal(live[basis],source[initial]) or
            not np.array_equal(live[basis],np.c_[f.time.values,f.time.values+np.timedelta64(1,"D")])):
        raise SchemaError("Extreme adjustment must retain actual original 24-hour UTC bounds")
    available=pd.to_datetime(raw.time,format="mixed",utc=True).dt.tz_localize(None)
    unique=np.unique(available)
    if len(unique)!=1 or unique[0] not in f.time.values:
        raise SchemaError("Independent measured daily observations must identify exactly one actual output UTC day, never a proxy clock")
    picked=f.sel(time=unique,drop=False)
    selected=live.sel(time=unique)
    plane=picked.isel(time=0,drop=True)
    rows=_measured(raw,source,unique,plane,target)
    prior=plane.interp(lat=xr.DataArray(rows.latitude.values,dims="site"),lon=xr.DataArray(rows.longitude.values,dims="site"))
    if not np.isfinite(prior).all():
        raise SchemaError("Extreme corrected model must really cover every independent station")
    rows["value"]=rows.value.to_numpy()-prior.values
    local=replace(ctx,sources=(EcoDataBundle(plane.to_dataset().assign_attrs(live.attrs)),),
            parameters={**p,"observation_crs":"EPSG:4326"},observations=rows)
    return local,selected,picked,plane,unique


def compute(ctx,plugin,stage):
    from .barnes_verified_calendar_residual import compute as interval_residual

    return interval_residual(ctx,plugin,stage,operation=B,namespace="extreme_day",background_mode="live_extreme_native_daily_background")
