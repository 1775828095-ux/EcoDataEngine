"""Bind one live Detail temperature field to an independently trained actual weather forest."""
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle
from ecodata.spatial.regridding import uses_unverified_centre_support
from .native_nearest_edk import _identity, _protected
from .raster_reconstruction_task import _selection_context, _utc_declared, grid_edges
from .station_rf_model_feature import _checked_raw_station
from .station_rf_native_roles import _covariate_instant


TEMPERATURES={"air_temperature","surface_air_temperature","near_surface_air_temperature"}
FEATURE="verified_modeled_detail_temperature"
ACTUAL="actual_live_detail_temperature_used_as_distinct_model_predictor"


def bind(context):
    if len(context.sources)!=1:
        return context,False
    bundle,=context.sources
    h=bundle.history
    if len(h)<2 or tuple(r.method for r in h[-2:])!=("fusion.spatiotemporal_detail","bridge.select_time"):
        return context,False
    from .station_rf_native_roles import _is_surface

    ds=bundle.dataset
    f=ds.get(context.variable)
    orig=h[-2].parameters; selection=h[-1].parameters
    known=orig.get("native_detail_sources_for_selected_quality",())
    if (f is None or f.attrs.get("units")!="K" or f.attrs.get("physical_variable") not in TEMPERATURES
            or f.attrs.get("spatial_semantics")!="cell_mean" or f.attrs.get("temporal_semantics")!="instantaneous"
            or uses_unverified_centre_support(ds,context.variable) or _protected(ds.attrs,f.attrs)
            or not _identity(ds) or ds.attrs.get("data_role")!="spatiotemporal_reconstruction"
            or ds.attrs.get("crs")!="EPSG:4326" or orig.get("reference_used") is not False
            or orig.get("coarse_constraint")!="exact declared cell-mean operator" or len(known)!=4
            or selection.get("selected_steps")!=1 or selection.get("interpolated") is not False
            or not np.isfinite(f).all() or f.size>4096 or not _utc_declared(ds,f)):
        raise SchemaError("Detail weather needs a distinct live independently verified bounded temperature model, not a measured substitute")
    for axis in ("lat","lon"):
        label=ds[axis].attrs.get("bounds") or ds[axis].encoding.get("bounds")
        if not label or label not in ds:
            raise SchemaError("Detail weather requires actual original cell area bounds before centre prediction")
        grid_edges(ds,axis)
    c=_selection_context(context)
    native=c.sources[0].dataset
    field=native[context.variable]
    raw=c.observations
    groups=dict(c.parameters.get("feature_groups") or {})
    fields=groups.get("weather")
    if (not _is_surface(native,field) or not isinstance(fields,(tuple,list)) or len(fields)<1
            or len(fields)!=len(set(fields)) or FEATURE in fields
            or len(c.auxiliaries)!=1 or not _checked_raw_station(raw,field)
            or str(raw.attrs.get("time_basis",raw.attrs.get("timezone",""))).strip().casefold() not in {"utc","z","+00:00"}
            or any(str(raw.attrs.get(k,"UTC")).strip().casefold() not in {"utc","z","+00:00"} for k in ("time_basis","timezone"))):
        raise SchemaError("Detail weather needs independent original measured train-only thermometers and named weather covariates")
    cov,=c.auxiliaries
    identities=(_identity(cov),_identity(raw))
    if (not all(identities) or len(set(identities))!=2 or any(sha256(k.encode()).hexdigest() in known for k in identities)
            or cov.attrs.get("crs")!="EPSG:4326" or _protected(cov.attrs)
            or cov.attrs.get("source_role") not in {"model_estimate","forecast","simulation"}
            or not _covariate_instant(cov,fields,field.time.values) or FEATURE in cov
            or any(not np.array_equal(field[axis],cov[axis]) for axis in ("lat","lon"))):
        raise SchemaError("Detail weather requires separate original independent temperature stations and exact native forecast support")
    when=pd.DatetimeIndex(pd.to_datetime(raw.time,utc=True,errors="coerce")).tz_localize(None)
    if when.hasnans or not np.all(when.values==field.time.values):
        raise SchemaError("Detail weather requires all independent thermometers at the same exact UTC")
    # Temperature's native physical area just provides a model predictor at
    # the known centers. The later RF never calls the model an observation.
    feature=field.assign_attrs(source_role="model_estimate",spatial_semantics="grid_estimate",
                              physical_definition="bounded modeled temperature sampled at native cell centers")
    cov=cov.copy(deep=False);cov[FEATURE]=feature
    groups["weather"]=[*fields,FEATURE]
    return replace(c,auxiliaries=(cov,),parameters={**c.parameters,"feature_groups":groups}),True
