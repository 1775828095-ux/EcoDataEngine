"""Independent measured EDK on its native lattice, then bin its actual predicted centres."""
from dataclasses import replace

import numpy as np
import xarray as xr
from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _grid, _identity, _protected, measured_surface_at_epoch

ROLE="edk_sample_mean_target_grid"
KEY="_executor_live_EDK_before_sample_mean"
MEAN="_executor_actual_EDK_sample_mean"
OP="fusion.kriging_edk"


def scope(context):
    if context.parameters.get(KEY) is not True:
        return context,None
    if context.auxiliaries or context.validation_reference is not None or len(context.sources)!=1:
        raise SchemaError("EDK sample-mean route needs actual direct numeric drift, not substituted auxiliaries")
    ds=context.sources[0].dataset
    f=_grid(ds,context.variable,label="Measured EDK before centre mean")
    if f.sizes["time"]!=1:
        raise SchemaError("EDK centre mean requires one actual native UTC, not pooled epochs")
    b=context.parameters.get(ROLE)
    g=context.parameters.get("target_grid")
    identities=(_identity(ds),_identity(context.observations),_identity(b),_identity(g)) if isinstance(b,xr.Dataset) and isinstance(g,xr.Dataset) else ()
    if not identities or not all(identities) or len(set(identities))!=4:
        raise SchemaError("EDK centre mean requires distinct original drift, measured source, native EDK grid and second bins")
    return measured_surface_at_epoch(context,ds,f,label="Measured EDK before centre mean")


def scope_mean(context,report):
    ds=context.sources[0].dataset
    f=ds[context.variable]
    t=context.parameters.get(ROLE)
    if (not isinstance(report,dict) or report.get("actual_same_utc_measured_EDK_before_centre_mean") is not True
            or report.get("parent_numeric_values_used") is not True
            or not isinstance(t,xr.Dataset) or t.attrs.get("crs")!="EPSG:4326"
            or _protected(t.attrs) or set(t.coords)!={"lat","lon"} or t.data_vars
            or f.dims!=("lat","lon") or f.time.ndim or f.attrs.get("spatial_semantics")!="grid_estimate"):
        raise SchemaError("Centre mean requires actual live same-UTC EDK predictions and new geometry-only bins")
    if any(not 2<=len(t[a])<len(ds[a]) or t[a].values[0]<ds[a].values[0] or t[a].values[-1]>ds[a].values[-1]
           or not np.all(np.diff(t[a])>0) for a in ("lat","lon")):
        raise SchemaError("EDK centre mean requires actual different coarser within-footprint bins")
    return replace(context,target_lat=tuple(t.lat.values),target_lon=tuple(t.lon.values),
                   parameters={**context.parameters,"target_grid":t,MEAN:True})
