"""Verified live dual-parent residual at one modeled station; earlier history is independent."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _identity
from .native_preprocessed_ratio import _held
from .station_series import _nearest, _regular_times, _same_station, _station_location

A="fusion.residual"
B="baseline.temporal_calendar_knn"
SITE="bridge.station_series"
KEY="_c9_verified_residual_site_roots"
MODEL={"model_estimate","forecast","simulation","model"}


def compile_rows(rows,key):
    row=rows[key]
    if len(row["parents"])!=1:
        return None
    site=rows[row["parents"][0]]
    if site["operation"]!=SITE or site["parameters"]!={"series_kind":"hourly"} or len(site["parents"])!=1:
        return None
    parent=rows[site["parents"][0]]
    if parent["operation"]!=A or len(parent["parents"])!=2:
        return None
    start=[rows[k] for k in parent["parents"]]
    if any(n["operation"]!="source" for n in start):
        return None
    return tuple(int(n["parameters"]["source"][6:]) for n in start)


def bind(context,sources,scope):
    v=context.variable
    native,obs=(sources[i].dataset for i in scope)
    current,=context.sources
    d=current.dataset
    params=context.parameters
    train=(params.get("prior_resources") or {}).get("training_reference")
    train=train if train is not None else params.get("training_reference")
    geo=params.get("verified_station_target")
    f=native.get(v)
    if (f is None or f.dims!=("time","lat","lon") or native.attrs.get("crs")!="EPSG:4326"
            or _held(native,f) or _identity(d)!=_identity(native) or not _identity(native) or not _identity(obs)
            or _identity(obs)==_identity(native) or native.attrs.get("source_role") not in MODEL
            or f.attrs.get("temporal_semantics")!="instantaneous" or f.attrs.get("physical_variable")!="air_temperature"
            or f.attrs.get("units")!="K" or not f.attrs.get("physical_definition")
            or any(f.time.attrs.get(k) or f.time.encoding.get(k) for k in ("bounds",)) or "time_bounds" in native
            or tuple(e.method for e in current.history)!=(A,SITE)
            or d[v].dims!=("time",) or d[v].attrs.get("spatial_semantics")!="point_estimate"
            or d.attrs.get("source_role")!="model_estimate" or not isinstance(geo,dict)):
        raise SchemaError("Residual station calendar needs the actual original UTC modeled grid, independent residual measurements and verified site, never a static or reopened raster")
    event,located=current.history
    if (event.parameters.get("background_parent_used") is not True
            or event.parameters.get("measured_observation_parent_used") is not True
            or event.parameters.get("observation_epochs")!=len(f.time)):
        raise SchemaError("Calendar cannot assume independent measured residual coverage for missing native UTC epochs")
    _same_station(_station_location(d,v),geo)
    label=_regular_times(native,f,np.timedelta64(1,"h"))
    actual=_regular_times(d,d[v],np.timedelta64(1,"h"))
    original,_,pixel=_nearest(f,native,geo,("lat","lon"))
    if (not np.array_equal(actual,label) or located.parameters.get("selected_parent_grid_coordinate")!=pixel
            or not np.array_equal(np.isnan(d[v].values),np.isnan(original.values)) or np.isinf(d[v]).any()):
        raise SchemaError("Calendar residual recovery may fill only native missing station hours, not an unverified residual hull mask")
    if (not isinstance(train,xr.Dataset) or not params.get("allow_training")
            or _identity(train) in {None,_identity(native),_identity(obs)}
            or train.attrs.get("ecodata_resource_for")!=native.attrs.get("source_id")
            or train.attrs.get("ecodata_resource_variable")!=v
            or train.attrs.get("source_id")!=geo.get("source_id")):
        raise SchemaError("Residual KNN needs separate actual earlier history, not reused current observations or an alternate site")
    cutoff=pd.Timestamp(label[0])
    if params.get("station_history_application_start") is not None:
        cutoff=min(cutoff,pd.Timestamp(params["station_history_application_start"]))
    return replace(context,parameters={**params,"station_history_application_start":cutoff.isoformat()})
