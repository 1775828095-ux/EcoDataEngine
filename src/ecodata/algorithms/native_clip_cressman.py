"""Recovery of C12 independent PM2.5 scalar epoch scope; reconstruction only."""
from dataclasses import replace
import numpy as np
import pandas as pd
from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _identity
from .native_metpy_daily import CRESSMAN,_quantity
from .live_station_residual_surface import surface

A="constraint.series_nonnegative"
B=CRESSMAN

def public(graph):
    if len(graph["nodes"])==2:
        a,b=graph["nodes"]
        if (a["algorithm"]==A and b["algorithm"]==B and len(a["parents"])==1
                and b["parents"]==[a["id"]] and b["id"]==graph["output"] and not a["parameters"] and not b["parameters"]):
            return a,b

def check(original,context,parent):
    from .metpy_measured_residual import _checked,RESOURCE
    live,=context.sources
    evidence=parent.get("report") or {}
    f=surface(original,original.get(context.variable),cube=True)
    d=live.dataset
    raw=surface(d,d.get(context.variable),cube=True)
    stations=_checked(context.parameters[RESOURCE])
    if (not _quantity(f,"particulate") or not _quantity(raw,"particulate")
            or f.attrs.get("spatial_semantics")!="grid_estimate" or raw.attrs.get("spatial_semantics")!="grid_estimate"
            or _identity(stations)==_identity(original) or _identity(d)!=_identity(original)
            or any(not np.array_equal(raw[k],f[k]) for k in f.dims)
            or not live.history or live.history[-1].method!=A
            or evidence.get("clipped_values")!=int(np.count_nonzero(f.values<0.))
            or live.history[-1].parameters.get("distribution_transform")!=raw.attrs.get("distribution_transform")
            or not np.isfinite(f).all() or not np.array_equal(raw.values,np.maximum(f.values,0.))
            or context.observations is not None or context.auxiliaries
            or context.model_constraints.get("nonnegative") is not True
            or any(f.attrs.get(k) or original.attrs.get(k) for k in
                   ("bias_adjustment_applied","calibration_signature","fusion_method","recovery_mask","distribution_transform"))
            or (stations.value<0).any()):
        raise SchemaError("Cressman residual needs live actual clipped model PM2.5 plus independent real nonnegative site measurements; cannot relabel a location as a network")
    timestamps=np.unique(pd.to_datetime(stations.time,format="mixed",errors="raise",utc=True).dt.tz_localize(None))
    match=np.flatnonzero(f.time.values==timestamps[0]) if len(timestamps)==1 else np.array([])
    if len(match)!=1 or not (f.values[int(match[0])]<0).any():
        raise SchemaError("Cressman residual requires the independently measured UTC to match one actually clipped model epoch")
    idx=int(match[0])
    return replace(context,sources=(replace(live,dataset=d.isel(time=idx)),)),original.isel(time=idx)
