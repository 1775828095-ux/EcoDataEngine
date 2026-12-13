"""Recovery of C12 direct explicit selected actual A interval→B; reconstruction only."""
from dataclasses import replace
import re
import numpy as np
from ecodata.core.exceptions import SchemaError
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT
from .metpy_centre_handoff import _geometry,_axes
from .native_nearest_edk import _identity
from .live_temporal_geometry import _held
from .raster_reconstruction_task import _utc_declared

A="temporal.semantic_resample"
B="raster_task.fusion.idw"
START="raster_interval_start_utc"

def public(graph):
    if len(graph["nodes"])==2:
        a,b=graph["nodes"]
        if (a["algorithm"]==A and set(a["parameters"])=={"target_time_frequency"}
                and b["algorithm"]==B and b["parents"]==[a["id"]] and len(a["parents"])==1
                and b["id"]==graph["output"] and START in b["parameters"]):
            return a,b

def prepare(ctx,parent):
    query=ctx.parameters.get(START)
    if query is None:return ctx,None
    source,=ctx.sources
    d=source.dataset; f=d.get(ctx.variable)
    event=source.history[-1] if source.history else None
    g=_geometry(ctx.parameters.get("target_grid"),"Interval IDW target")
    if (not isinstance(query,str) or not re.fullmatch(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d(?::\d\d)?",query)
            or parent.get("algorithm")!=A or event is None or event.method!=A or f is None or f.dims!=("time","lat","lon")
            or f.attrs.get("temporal_semantics")!="interval_mean" or f.attrs.get("physical_variable")!="air_temperature"
            or f.attrs.get("units")!="K" or not np.isfinite(f).all() or (f<=0).any()
            or f.attrs.get("spatial_semantics") not in {"grid_estimate","cell_mean"}
            or d.attrs.get("crs")!="EPSG:4326" or not _identity(d) or _identity(g)==_identity(d)
            or d.attrs.get("source_role") not in {"model_estimate","simulation","model","forecast"}
            or not _utc_declared(d,f) or _held(d,f) or ctx.observations is not None
            or ctx.auxiliaries or ctx.validation_reference is not None
            or ctx.model_constraints.get("target_spatial_semantics") in {"cell_mean","flux"}):
        raise SchemaError("Raster IDW needs the live verified semantic temperature result, one explicit UTC interval and a different approved centre grid")
    time=f.time
    name=time.attrs.get("bounds") or time.encoding.get("bounds")
    limits=d.get(name)
    requested=np.datetime64(query,"ns")
    source_axes,target_axes=_axes(d),_axes(g)
    if (time.dtype.kind!="M" or np.isnat(time.values).any() or limits is None or limits.dtype.kind!="M"
            or limits.shape!=(time.size,2) or limits.dims[0]!="time" or np.isnat(limits).any()
            or not (np.array_equal(time,limits.values[:,0]) or np.array_equal(time,limits.values[:,1]))
            or not np.all(limits.values[:,0]<limits.values[:,1])
            or not np.array_equal(limits.values[1:,0],limits.values[:-1,1])
            or len(which:=np.flatnonzero(limits.values[:,0]==requested))!=1):
        raise SchemaError("The explicit IDW interval start must name one actual A output interval; never choose an hour silently")
    ix=int(which[0])
    if ("time" in g.coords and (g.time.ndim or not _utc_declared(g,g.time) or g.time.values!=time.values[ix])
            or f.sizes["lat"]*f.sizes["lon"]*g.sizes["lat"]*g.sizes["lon"]>2_000_000
            or any(t[0]<a[0] or t[-1]>a[-1] for a,t in zip(source_axes,target_axes))
            or all(np.isin(t,a).all() for a,t in zip(source_axes,target_axes))):
        raise SchemaError("Interval IDW needs distinct in-domain centres and compatible UTC geometry, not duplicate coverage")
    live=d.isel(time=ix)
    return replace(ctx,sources=(replace(source,dataset=live),)),(live,name,limits.values[ix])

def finish(ctx,result,proof):
    source,name,limits=proof
    d=result.data.dataset;f=d[ctx.variable]
    if (set(f.dims)!={"lat","lon"} or "time" not in f.coords or f.time.ndim or f.time.values!=source.time.values
            or not np.isfinite(f).all() or result.report.get("boundary_extended_pixels")!=0):
        raise SchemaError("IDW must consume the actual selected interval without inventing extra cells or periods")
    if name in d and not np.array_equal(d[name],limits):
        raise SchemaError("IDW may not change the actual original interval bounds")
    if name not in d:d[name]=source[name]
    d.time.attrs={**source.time.attrs,"bounds":name}
    unit=source.time.encoding.get("units") or "seconds since 1970-01-01"
    d.time.encoding["units"]=d[name].encoding["units"]=unit
    tags=dict(spatial_semantics="grid_estimate",areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
               temporal_semantics="interval_mean",source_role="model_estimate",ecodata_resource_provenance="model_estimate")
    d.attrs.update(tags);f.attrs.update(tags)
    return replace(result,report={**result.report,"actual_selected_A_interval":[str(t) for t in limits],
              "modelled_centres_used":True,"area_created":False,"measured_values_assumed":False})
