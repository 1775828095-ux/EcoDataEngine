"""One selected original pressure plane can enter Detail if all roles share it."""
from dataclasses import replace

import numpy as np

from ecodata.core.exceptions import SchemaError
from ecodata.spatial.regridding import uses_unverified_centre_support
from .native_nearest_edk import _identity, _protected
from .pressure_plane import _SCALES, _pressure_axes, _verified_values
from .raster_reconstruction_task import _utc_declared, edges, grid_edges


def native_pressure_context(context):
    chosen=[i for i,b in enumerate(context.sources) if b.history and b.history[-1].method=="vertical.metpy"]
    if not chosen:
        return context,None
    message="Detail pressure requires one original exactly selected native layer and the same area, pressure, and UTC support on every independent role"
    if len(chosen)!=1 or chosen[0]!=context.parameters.get("fine_index"):
        raise SchemaError(message)
    i=chosen[0]
    parent=context.sources[i]
    raw=parent.dataset
    f=raw.get(context.variable)
    p=_pressure_axes(f) if f is not None else []
    report=parent.history[-1].parameters
    if len(p)!=1 or not p[0].dims or len(_verified_values(p[0]))!=1:
        raise SchemaError(message)
    head=p[0]
    val=float(head.item())
    pascal=val*_SCALES[head.attrs["units"]]
    if (set(f.dims)!={"time","lat","lon",head.name} or report.get("method")!="exact selection"
            or report.get("vertical_coordinate")!=head.name or report.get("target_levels")!=[val]
            or report.get("output_unit")!=head.attrs["units"]):
        raise SchemaError(message)
    selected=raw.isel({head.name:0},drop=False)
    sources=list(context.sources)
    sources[i]=replace(parent,dataset=selected)
    contract=context.parameters["reconstruction"]
    all_roles=(*[source.dataset for source in sources],contract.fine,contract.coarse)
    for one in all_roles:
        x=one.get(context.variable)
        p=_pressure_axes(x) if x is not None else []
        t=x.coords.get("time") if x is not None else None
        if (x is None or set(x.dims)!={"time","lat","lon"} or len(p)!=1 or p[0].dims
                or _verified_values(p[0]).size!=1 or float(p[0].item())*_SCALES[p[0].attrs["units"]]!=pascal
                or "z" in x.coords or not _identity(one) or _protected(one.attrs,x.attrs)
                or one.attrs.get("crs")!="EPSG:4326" or x.attrs.get("spatial_semantics")!="cell_mean"
                or uses_unverified_centre_support(one,context.variable)
                or x.attrs.get("temporal_semantics")!="instantaneous" or t is None or t.dims!=("time",)
                or t.dtype.kind!="M" or not len(t) or np.isnat(t.values).any()
                or not np.all(np.diff(t.values)>np.timedelta64(0,"ns")) or not _utc_declared(one,x)
                or t.attrs.get("bounds") or t.encoding.get("bounds") or "time_bounds" in one
                or any(not f.attrs.get(k) or f.attrs[k]!=x.attrs.get(k) for k in ("physical_variable","units"))):
            raise SchemaError(message)
        for axis in ("lat","lon"):
            q=one[axis].attrs.get("bounds") or one[axis].encoding.get("bounds")
            if not q or q not in one or not np.allclose(grid_edges(one,axis),edges(one[axis]),rtol=0,atol=1e-10):
                raise SchemaError(message)
    if len({_identity(on) for on in all_roles})!=4:
        raise SchemaError(message)
    return replace(context,sources=tuple(sources)),pascal
