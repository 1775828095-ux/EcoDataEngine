"""Keep proven native intervals through ordinary raster cubic then exact UTC means."""
from dataclasses import replace
from time import perf_counter

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import TransformRecord
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT
from .contracts import AlgorithmResult
from .live_temporal_geometry import _held
from .metpy_centre_handoff import _geometry,_axes
from .native_nearest_edk import _identity
from .raster_reconstruction_task import _utc_declared

A="raster_task.spatial.xarray_cubic"
B="temporal.semantic"
LINEAR="raster_task.station.metpy_linear"
LINEAR_B="temporal.semantic_resample"
PAIRS={(A,B),(LINEAR,LINEAR_B)}
LINEAR_NAME="actual_native_raster_metpy_linear_interval_means"
NAME="actual_native_cubic_interval_means"
KEY="_executor_native_cubic_interval_route"


def public(graph):
    if len(graph["nodes"])==2:
        a,b=graph["nodes"]
        if ((a["algorithm"],b["algorithm"]) in PAIRS and len(a["parents"])==1
                and b["parents"]==[a["id"]] and graph["output"]==b["id"] and not a["parameters"]
                and set(b["parameters"])=={"target_time_frequency"}):
            return a,b


def compiled(records):
    out={}
    for key,b in records.items():
        if (b["operation"] not in {B,LINEAR_B} or len(b["parents"])!=1
                or set(b["parameters"])!={"target_time_frequency"}):
            continue
        k=b["parents"][0];a=records[k]
        if ((a["operation"],b["operation"]) in PAIRS and len(a["parents"])==1 and not a["parameters"]
                and records[a["parents"][0]]["operation"]=="source"
                and sum(k in other["parents"] for other in records.values())==1):
            out[k]=("produce",b["parameters"]["target_time_frequency"])
            out[key]=("consume",b["parameters"]["target_time_frequency"])
    return out


def prepare(ctx,frequency,producer=A):
    if len(ctx.sources)!=1:
        raise SchemaError("Cubic UTC means require exactly one native modeled source")
    source=ctx.sources[0];d=source.dataset;v=ctx.variable
    f=d.get(v)
    g=_geometry(ctx.parameters.get("target_grid"),"Actual scoped raster cubic geometry")
    if ("time" in g.coords or not _identity(d) or _identity(d)==_identity(g) or f is None or f.dims!=("time","lat","lon")
            or source.history or ctx.observations is not None or ctx.validation_reference is not None or ctx.auxiliaries
            or ctx.model_constraints.get("require_uncertainty") or ctx.parameters.get("require_uncertainty")
            or ctx.model_constraints.get("target_spatial_semantics") in {"cell_mean","flux"}
            or not 4<=f.sizes["time"]<=168 or f.size>131_072 or _held(d,f)
            or d.attrs.get("crs")!="EPSG:4326" or d.attrs.get("source_role") not in {"model","simulation","forecast","model_estimate"}
            or f.attrs.get("spatial_semantics") not in {"grid_estimate","cell_mean"}
            or f.attrs.get("temporal_semantics")!="interval_mean" or not _utc_declared(d,f)
            or f.attrs.get("physical_variable")!="air_temperature" or f.attrs.get("units")!="K"
            or f.attrs.get("data_kind")!="continuous" or not np.isfinite(f).all() or (f<=0).any()
            or any(f.attrs.get(k) or d.attrs.get(k) for k in ("recovery_mask","bias_adjustment_applied","fusion_method"))):
        raise SchemaError("Raster cubic before time means needs complete actual UTC hourly temperature intervals, not generated hours, labels or area reference")
    clock=f.time
    name=clock.attrs.get("bounds") or clock.encoding.get("bounds")
    edges=d.get(name) if name else None
    if (clock.dtype.kind!="M" or np.isnat(clock.values).any() or edges is None or edges.dtype.kind!="M"
            or edges.dims[0]!="time" or edges.shape!=(clock.size,2) or np.isnat(edges.values).any()
            or not np.all(edges.values[:,1]-edges.values[:,0]==np.timedelta64(1,"h"))
            or not np.array_equal(edges.values[1:,0],edges.values[:-1,1])
            or not (np.array_equal(clock,edges.values[:,0]) or np.array_equal(clock,edges.values[:,1]))):
        raise SchemaError("Cubic UTC means cannot infer missing or displaced original interval bounds")
    try:
        delta=pd.tseries.frequencies.to_offset(frequency).nanos
    except (AttributeError,ValueError,TypeError):
        raise SchemaError("Cubic UTC means require an explicit fixed target period in whole hours") from None
    n, leftover=divmod(delta,3_600_000_000_000)
    start=pd.Timestamp(edges.values[0,0]);end=pd.Timestamp(edges.values[-1,1])
    if (leftover or not 2<=n<=24 or len(clock)%n or start.floor(frequency)!=start or end.floor(frequency)!=end):
        raise SchemaError("Cubic UTC means require full aligned UTC groups of 2–24 hours, never partial periods")
    original,target=_axes(d),_axes(g)
    if (clock.size*len(target[0])*len(target[1])>131_072 or min(map(len,original))<(4 if producer==A else 3)
            or any(len(a)<2 or c[0]>=a[0] or a[-1]>=c[-1] or not np.array_equal(a,z)
                   for c,a,z in zip(original,target,(ctx.target_lat,ctx.target_lon)))):
        raise SchemaError("Raster cubic needs a distinct interior target geometry and four real donors per axis; no boundary extension")
    return f,g,edges,int(n)


def run(ctx,plugin,spec):
    started=perf_counter()
    source=ctx.sources[0];f,g,edges,n=spec;d=source.dataset;v=ctx.variable
    fields=[]
    for i,stamp in enumerate(f.time.values):
        # This is the actual existing numerical raster spatial plugin. Each
        # two-dimensional fit contributes one layer, on its unchanged clock.
        snapshot=d.isel(time=i).drop_vars(edges.name)
        z=plugin.run(replace(ctx,sources=(replace(source,dataset=snapshot),)))
        a=z.data.dataset[v]
        if (a.dims!=("lat","lon") or not np.isfinite(a).all() or (a<=0).any() or a.time.ndim or a.time.values!=stamp
                or any(not np.array_equal(a[k],g[k]) for k in ("lat","lon"))
                or z.report.get("boundary_extended_pixels")!=0):
            raise SchemaError("Each original interval cubic interpolation must keep its exact UTC and interior centres")
        fields.append(a.values.copy())
    tags=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate",spatial_semantics="grid_estimate",
               areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
               spatial_support_basis="spatial estimates at actual centres; never destination area")
    out=xr.Dataset({v:(f.dims,np.stack(fields),{**f.attrs,**tags}),edges.name:edges.variable},
        coords=dict(time=f.time,lat=g.lat,lon=g.lon),attrs={**d.attrs,**tags})
    out.time.attrs.update(time_basis="UTC",timezone="UTC",bounds=edges.name)
    method=plugin.spec.id
    report={(NAME if method==A else LINEAR_NAME):True,"source_intervals":len(fields),"complete_hours_per_requested_bin":n,
            "has_exact_original_bounds":True,"boundary_extended_pixels":0,"destination_area_statistic_verified":False}
    new=replace(source,dataset=out,history=source.history+(TransformRecord(method,report,f.size,out[v].size,perf_counter()-started),))
    return AlgorithmResult(new,method,report)


def finish(ctx,result,parent):
    p=parent.get("report") or {}
    source=ctx.sources[0];event=source.history[-1] if source.history else None
    method=parent.get("algorithm")
    marker=NAME if method==A else LINEAR_NAME
    if method not in {A,LINEAR} or p.get(marker) is not True or event is None or event.method!=method or event.parameters.get(marker) is not True:
        raise SchemaError("Temporal means need actual live supported raster interpolation and unchanged physical UTC intervals")
    raw=source.dataset
    v=ctx.variable
    f=raw[v];d=result.data.dataset;out=d[v]
    n=p["complete_hours_per_requested_bin"]
    expected=f.values.reshape(-1,n,*f.shape[1:]).mean(1)
    edges=raw[raw.time.attrs["bounds"]].values.reshape(-1,n,2)
    actual=np.column_stack([edges[:,0,0],edges[:,-1,1]])
    if (out.shape!=expected.shape or not np.allclose(out,expected,atol=1e-9,rtol=0)
            or "time_bounds" not in d or not np.array_equal(d.time_bounds,actual)
            or not all(np.array_equal(f[k],out[k]) for k in ("lat","lon"))):
        raise SchemaError("UTC semantic output must use the actual raster cubic planes with complete physical support")
    tags=dict(spatial_semantics="grid_estimate",temporal_semantics="interval_mean",
            areal_support_status=UNVERIFIED_CENTRE_SUPPORT)
    d.attrs.update(tags);out.attrs.update(tags)
    unit=raw.time.encoding.get("units") or "seconds since 1970-01-01"
    d.time.encoding["units"]=d.time_bounds.encoding["units"]=unit
    return replace(result,report={**result.report,("actual_cubic_interval_means_used" if method==A else "actual_raster_metpy_interval_means_used"):True,
                    "verified_complete_UTC_bins":len(expected),"area_created":False})
