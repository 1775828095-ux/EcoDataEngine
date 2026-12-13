"""Preserve real native station supports across actual prior Scaling before short linear fill."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr

from .native_nearest_edk import _identity
from .native_preprocessed_ratio import _held
from .station_series import _intervals, _regular_times, _same_station, _station_location

A="bias.xsdba_scaling"
B="reconstruction.daily_linear"
KEY="_c10_same_station_daily_scaling_before_linear"
RECEIPT="verified_scaling_model_station_daily_support"


def compile_a(rows,key,context):
    row=rows[key]
    if (row["operation"]!=A or len(row["parents"])!=1 or rows[row["parents"][0]]["operation"]!="source"
            or not any(n["operation"]==B and n["parents"]==[key] for n in rows.values())):
        return False
    index=int(rows[row["parents"][0]]["parameters"]["source"][6:])
    f=context.sources[index].dataset.get(context.variable)
    return bool(f is not None and f.dims==("time","lat","lon") and f.shape[1:]==(1,1)
                and f.attrs.get("physical_variable")=="precipitation_amount"
                and f.attrs.get("spatial_semantics")=="point")


def validate(context,ref,hist):
    if context.parameters.get(KEY) is not True:
        return None
    from .prior_graph_replay import validate_replay_binding

    a,=context.sources
    d=a.dataset
    v=context.variable
    p=context.parameters
    resources=p.get("prior_resources") or {}
    native,obs=(resources.get(role) for role in ("historical_simulation","training_reference"))
    if (a.history or not _identity(d) or _held(d,d[v]) or p.get("adjustment_kind","+")!="+"
            or d.attrs.get("source_role") not in {"forecast","simulation","model","model_estimate"}
            or not isinstance(native,xr.Dataset) or not isinstance(obs,xr.Dataset) or context.validation_reference is not None):
        raise ValueError("Daily station Scaling needs independent earlier original paired rain, not unverified arrays or locked data")
    site=_station_location(d,v)
    bounds=[]
    for raw,measured in ((d,False),(native,False),(obs,True)):
        f=raw[v]
        if _held(raw,f):
            raise ValueError("Protected holdout data cannot fit the earlier station Scaling")
        if (f.dims!=("time","lat","lon") or f.shape[1:]!=(1,1) or f.attrs.get("units")!="mm/day"
                or f.attrs.get("temporal_semantics")!="accumulation" or f.attrs.get("physical_variable")!="precipitation_amount"
                or f.attrs.get("spatial_semantics")!="point" or np.isinf(f).any()
                or np.any(f.values[np.isfinite(f.values)]<0) or not f.attrs.get("physical_definition")
                or f.attrs["physical_definition"]!=d[v].attrs.get("physical_definition")):
            raise ValueError("Daily Scaling→linear requires same native physical rain unit, station, and real 24-hour UTC intervals")
        _same_station(_station_location(raw,v,measured=measured),site)
        day=np.timedelta64(1,"D")
        labels=_regular_times(raw,f,day)
        _,b,_=_intervals(raw,labels,day,required=True)
        bounds.append(b.values)
    start=pd.Timestamp(bounds[0][0,0])
    for role,raw,array in (("historical_simulation",native,hist),("training_reference",obs,ref)):
        validate_replay_binding(role,raw,d,v,start)
        if (raw.attrs.get("ecodata_resource_for")!=d.attrs.get("source_id")
                or raw.attrs.get("ecodata_resource_variable")!=v or not np.isfinite(raw[v]).all()
                or raw.sizes["time"]<30 or not raw[v].equals(array)):
            raise ValueError("Actual earlier Scaling inputs must be complete original earlier pairs, not replaced arrays")
    if not np.array_equal(bounds[1],bounds[2]) or bounds[1][-1,1]>=bounds[0][0,0]:
        raise ValueError("Scaling earlier intervals must exactly match and strictly precede the original application")
    delta=float((obs[v]-native[v]).mean())
    return d[v].attrs,site,delta,len(bounds[1])


def after(context,output,report,proof):
    if proof is None:
        return output
    attrs,site,delta,n_train=proof
    v=context.variable
    d=context.sources[0].dataset
    x,y=d[v],output[v]
    if (not np.array_equal(y.time,x.time) or not np.array_equal(output.time_bounds,d.time_bounds)
            or not np.allclose(y.values,x.values+delta,rtol=0,atol=1e-9,equal_nan=True)
            or np.any(y.values[np.isfinite(y.values)]<0)):
        raise ValueError("Actual additive Scaling must keep true missing dates and native clock while changing retained model rain")
    out=output.copy(deep=False)
    evidence=dict(site=site,earlier_pairs=n_train,native_days_not_filled_by_scaling=int(np.isnan(x).sum()),
                  original_physical_bounds_unchanged=True)
    info=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate",spatial_semantics="point_estimate",
              **{RECEIPT:True})
    out.attrs.update(info)
    out[v].attrs={**attrs,**{k:y.attrs[k] for k in ("bias_adjustment","history") if k in y.attrs},**info}
    report[RECEIPT]=evidence
    return out


def scope(context):
    source,=context.sources
    d=source.dataset
    v=context.variable
    steps=source.history
    if not d[v].attrs.get(RECEIPT):
        return None
    event=steps[-1] if len(steps)==1 else None
    proof=event.parameters.get(RECEIPT) if event and event.method==A else None
    if not isinstance(proof,dict):
        return None
    actual=_station_location(d,v)
    _same_station(actual,proof["site"])
    if not proof.get("original_physical_bounds_unchanged") or not _identity(d):
        return None
    return proof["site"]


def bind(context):
    if target:=scope(context):
        return replace(context,parameters={**context.parameters,"verified_station_target":target})
    return context
