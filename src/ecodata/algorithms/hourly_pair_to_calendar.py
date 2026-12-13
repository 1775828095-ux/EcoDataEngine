"""Verify two live same-station modeled recovery inputs before independent long backup."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr

from .hourly_disjoint_backup import BOUND, Verified
from .native_nearest_edk import _identity
from .native_preprocessed_ratio import _held
from .station_series import _hourly_definition,_regular_times,_same_station,_station_location

A="fusion.series_missing_fallback"
B="baseline.temporal_calendar_knn"
KEY="_c10_two_original_hourly_models_before_calendar"
MODEL={"forecast","simulation","model","model_estimate"}


def _roots(a,b,key,looks):
    if (a.get(key)!=A or b.get(key)!=B or b["parents"]!=[a.get("id")] or len(a["parents"])!=2
            or len(set(a["parents"]))!=2
            or set(a["parameters"])!={"primary_index"} or type(i:=a["parameters"]["primary_index"]) is not int or i not in {0,1}
            or any(not looks(k) for k in a["parents"])):
        return None
    return a["parents"][i],a["parents"][1-i]


def public(graph):
    return (_roots(*graph["nodes"],"algorithm",lambda p:p.startswith("source:"))
            if len(graph["nodes"])==2 and graph["nodes"][-1]["id"]==graph["output"] else None)


def compile_at(rows,key,sources,v):
    b=rows[key]
    parents=b["parents"]
    if len(parents)!=1:return None
    a=rows[parents[0]]
    scoped=_roots({**a,"id":parents[0]},b,"operation",lambda p:rows[p]["operation"]=="source")
    if scoped is None:return None
    roots=tuple(int(rows[p]["parameters"]["source"][6:]) for p in scoped)
    field=sources[roots[0]].dataset.get(v)
    return roots if (field is not None and field.dims==("time",) and field.attrs.get("physical_variable")=="air_temperature"
                     and field.attrs.get("spatial_semantics")=="point") else None


def clock(ds,v,*,measured=False):
    f=ds[v]
    if (not _identity(ds) or _held(ds,f) or ds.attrs.get("crs")!="EPSG:4326" or f.dims!=("time",)
            or f.attrs.get("physical_variable")!="air_temperature" or f.attrs.get("spatial_semantics")!="point"
            or f.attrs.get("units")!="K" or not f.attrs.get("physical_definition") or np.isinf(f).any()
            or (not measured and ds.attrs.get("source_role") not in MODEL)):
        raise ValueError("Hourly fallback needs actual identified collocated model point series and independent measured history")
    t=_regular_times(ds,f,np.timedelta64(1,"h"))
    meaning,bounds,convention=_hourly_definition(ds,f,t)
    if meaning!="interval_mean" or bounds is None or convention not in (0,1):
        raise ValueError("Hourly fallback needs authentic 1-hour UTC Kelvin means, not an invented or instantaneous clock")
    return _station_location(ds,v,measured=measured),t,bounds.values,convention


def bind(context,sources,scope,*,terminal):
    primary,spare=(sources[j] for j in scope)
    actual,=context.sources
    d=actual.dataset
    v=context.variable
    candidate=(context.parameters.get("prior_resources") or {}).get("training_reference")
    if (primary.history or spare.history or len(actual.history)!=1 or actual.history[-1].method!=A
            or not isinstance(candidate,xr.Dataset) or not context.parameters.get("allow_training")
            or context.validation_reference is not None):
        raise ValueError("Long hourly backup requires actual live paired fallback followed by a separately bound earlier thermometer")
    p,s=primary.dataset,spare.dataset
    live=[clock(f,v) for f in (p,s,d)]
    train=clock(candidate,v,measured=True)
    ids=tuple(_identity(ds) for ds in (p,s,candidate))
    if (not all(ids) or len(set(ids))!=3 or _identity(d)!=ids[0]
            or candidate.attrs.get("ecodata_resource_for")!=p.attrs.get("source_id")
            or candidate.attrs.get("ecodata_resource_variable")!=v):
        raise ValueError("Hourly short and long fallback require three distinct independent source identities")
    for other in (*live[1:],train):
        _same_station(live[0][0],other[0])
        if other[3]!=live[0][3]:
            raise ValueError("Hourly paired fallback needs the same actual start/end clock convention on all products")
    if any(not np.array_equal(r[2],live[0][2]) for r in live[1:]):
        raise ValueError("Actual hourly model availability must describe the exact same UTC native intervals")
    if any(o[v].attrs.get("physical_definition")!=p[v].attrs.get("physical_definition") for o in (s,d,candidate)):
        raise ValueError("All hourly inputs must describe the same physical temperature quantity")
    cutoff=pd.Timestamp(live[0][2][0,0])
    params=context.parameters
    if params.get("station_history_application_start") is not None:
        cutoff=min(cutoff,pd.Timestamp(params["station_history_application_start"]))
    if len(train[1])<7*24 or not np.isfinite(candidate[v]).all() or pd.Timestamp(train[2][-1,1])>=cutoff:
        raise ValueError("Long hourly fallback requires complete earlier measurements before the original application")
    a,b=p[v].values,s[v].values
    short=(~np.isfinite(a))&np.isfinite(b)
    expected=np.where(np.isfinite(a),a,b)
    if (not np.array_equal(expected,d[v].values,equal_nan=True)
            or int(short.sum())!=actual.history[-1].parameters.get("filled")):
        raise ValueError("Calendar fallback must preserve actual prior two-source filled values and only fill its remaining native gaps")
    proof=Verified(A,candidate.attrs["source_id"],short,~np.isfinite(expected),
                   terminal and params.get("_workflow_calendar_window") is not None)
    return replace(context,parameters={**params,BOUND:proof,"verified_station_target":train[0],
                "station_history_application_start":cutoff.isoformat()}),proof
