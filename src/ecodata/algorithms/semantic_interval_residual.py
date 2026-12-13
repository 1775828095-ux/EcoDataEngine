"""Pass verified same-window independent station averages to the real residual kernel."""
from dataclasses import replace

import numpy as np

from ecodata.core.exceptions import SchemaError
from .live_temporal_geometry import _held
from .native_nearest_edk import _identity, _protected, _PROTECTED
from .raster_reconstruction_task import _utc_declared
from .workflow_station_ports import checked_observation_parent

A="temporal.semantic_resample"
B="fusion.residual"
KEY="_executor_actual_resampled_interval_residual_source"
PREPARE="_executor_bounded_interval_residual_producer"
VERIFIED=object()
NATIVE="_executor_verified_original_residual_before_interval_aggregation"


def root(records,row,ctx):
    if row["operation"]!=B or len(row["parents"])!=2:
        return None
    upstream,second=(records[k] for k in row["parents"])
    if upstream["operation"]!=A or second["operation"]!="source" or len(upstream["parents"])!=1:
        return None
    p=records[upstream["parents"][0]]
    if p["operation"]!="source":
        return None
    ix=int(p["parameters"]["source"][6:])
    field=ctx.sources[ix].dataset.get(ctx.variable)
    return ix if field is not None and field.attrs.get("temporal_semantics")=="interval_mean" else None


def bounds(d,f):
    if (f.dims!=("time","lat","lon") or set(f.coords)!=set(f.dims) or not 2<=f.time.size<=192
            or f.size>200_000 or not _utc_declared(d,f) or _held(d,f) or not np.isfinite(f).all()
            or not _identity(d) or d.attrs.get("crs")!="EPSG:4326"
            or d.attrs.get("source_role") not in {"model","simulation","model_estimate","forecast"}
            or f.attrs.get("source_role",d.attrs["source_role"]) not in {"model","simulation","model_estimate","forecast"}
            or f.attrs.get("temporal_semantics")!="interval_mean" or not f.attrs.get("physical_definition")
            or f.attrs.get("spatial_semantics") not in {"grid_estimate","cell_mean"}
            or f.attrs.get("physical_variable")!="air_temperature" or f.attrs.get("units")!="K"
            or f.lat.size<3 or f.lon.size<3
            or any(not np.isfinite(f[k]).all() or not (np.diff(f[k])>0).all() for k in ("lat","lon"))):
        raise SchemaError("Interval residual requires a bounded unprotected, identified WGS84 UTC temperature model in K")
    t=f.time
    name=t.attrs.get("bounds") or t.encoding.get("bounds")
    z=d.get(name)
    if (t.dtype.kind!="M" or z is None or z.dims[:1]!=("time",) or z.shape!=(len(t),2)
            or z.dtype.kind!="M" or np.isnat(t.values).any() or np.isnat(z.values).any()
            or not np.all(z.values[:,1]>z.values[:,0])
            or not np.array_equal(z.values[:-1,1],z.values[1:,0])
            or not any(np.array_equal(t.values,z.values[:,k]) for k in (0,1))):
        raise SchemaError("Interval residual requires actual complete UTC boundaries, not nominal window labels")
    return z.values.astype("datetime64[ns]")


def preflight(ctx):
    """Cap the resampler before it allocates overlap weights."""
    from pandas.tseries.frequencies import to_offset

    original,=ctx.sources
    ds=original.dataset
    if original.history or ctx.parameters.get("require_uncertainty") or ctx.model_constraints.get("require_uncertainty"):
        raise SchemaError("Interval residual preflight needs an original model and does not estimate uncertainty")
    limits=bounds(ds,ds[ctx.variable])
    try:
        width=to_offset(ctx.parameters.get("target_time_frequency")).nanos
    except (TypeError,ValueError,AttributeError):
        raise SchemaError("Interval residual requires a fixed physically bounded UTC downsampling frequency") from None
    duration=(limits[:,1]-limits[:,0]).astype("timedelta64[ns]").astype("int64")
    # Fixed larger target windows and a hard bounded span avoid enormous
    # time-index and overlap allocations even for calendar years apart.
    whole=int((limits[-1,1]-limits[0,0]).astype("timedelta64[ns]").astype("int64"))
    if width<=max(duration) or not 2<=whole//width<=96:
        raise SchemaError("Interval residual cannot upsample, select an unchanged window, or generate more than 96 UTC bins")


def bind(ctx,original,meta):
    live,peer=ctx.sources
    o,d,r=original.dataset,live.dataset,peer.dataset
    v=ctx.variable;f=d[v];before=o[v]
    nr,windows=bounds(o,before),bounds(d,f)
    last=live.history[-1] if live.history else None
    if (original.history or peer.history or not last or last.method!="temporal.semantic_resample"
            or last.parameters.get("extrapolation") is not False or last.parameters.get("temporal_semantics")!="mean"
            or meta.get("algorithm")!=A or _identity(o)!=_identity(d) or not _identity(r)
            or _identity(r)==_identity(o) or r.attrs.get("ecodata_resource_for") not in (None,o.attrs.get("source_id"))
            or "value" not in r or _protected(r.attrs,r.value.attrs)
            or r.attrs.get("temporal_semantics")!="interval_mean"
            or r.attrs.get("physical_definition")!=f.attrs["physical_definition"]
            or r.attrs.get("time_basis")!="UTC" or r.attrs.get("crs")!="EPSG:4326"
            or before.attrs["physical_definition"]!=f.attrs["physical_definition"]
            or {"z","pressure","height"} & set(r.variables)
            or any(not np.array_equal(f[k],before[k]) for k in ("lat","lon"))
            or any(r[k].size>16384 or np.isin(np.char.lower(np.char.strip(r[k].values.astype(str))),list(_PROTECTED)).any()
                   for k in ("split","partition","dataset_split","data_role","source_role") if k in r)):
        raise SchemaError("Interval residual needs the actual physical interval-model result and independent unscored measured windows")
    ii=np.searchsorted(nr[:,0],windows[:,0])
    jj=np.searchsorted(nr[:,1],windows[:,1])
    if (np.any(ii>=len(nr)) or np.any(jj>=len(nr)) or np.any(jj<=ii)
            or not np.array_equal(nr[ii,0],windows[:,0]) or not np.array_equal(nr[jj,1],windows[:,1])
            or not np.array_equal(windows[:,1],f.time.values)):
        raise SchemaError("Residual windows must cover complete actual native intervals without fractional windows or upsampling")
    duration=(nr[:,1]-nr[:,0])/np.timedelta64(1,"s")
    for k,(a,b) in enumerate(zip(ii,jj,strict=True)):
        expected=np.average(before.values[a:b+1],axis=0,weights=duration[a:b+1])
        if not np.allclose(f.values[k],expected,atol=1e-10,rtol=0):
            raise SchemaError("Residual must use the actual interval means from the live A operation")
    measured=station_intervals(r,f,windows,strict=False)
    return replace(ctx,sources=(live,replace(peer,dataset=measured)),
                   parameters={**ctx.parameters,KEY:VERIFIED})

def station_intervals(r,f,windows,*,strict=True):
    if not {"interval_start","interval_end"}<=set(r) or r.value.ndim!=1 or not 3*len(windows)<=r.value.size<=16384:
        raise SchemaError("Measured stations need independent original starts and ends, not snapshots")
    measured=checked_observation_parent(r,field_metadata={},interval_mean=True)
    start=measured.interval_start.values
    end=measured.interval_end.values
    k=np.searchsorted(windows[:,1],end)
    if (np.any(k>=len(windows)) or not np.array_equal(windows[k,1],end) or not np.array_equal(windows[k,0],start)
            or not np.array_equal(measured.time,end) or not np.array_equal(np.unique(k),np.arange(len(windows)))):
        raise SchemaError("Station means need the exact same UTC starting and ending boundaries as every resampled model period")
    xy=np.column_stack([measured.latitude,measured.longitude])
    if (np.any(xy[:,0]<f.lat.values[0]) or np.any(xy[:,0]>f.lat.values[-1]) or
            np.any(xy[:,1]<f.lon.values[0]) or np.any(xy[:,1]>f.lon.values[-1]) or
            any(len(np.unique(xy[k==i],axis=0))!=int(np.sum(k==i)) for i in range(len(windows)))):
        raise SchemaError("Measured interval station sites must be distinct and inside actual model support")
    if strict and measured.value.size!=r.value.size:
        raise SchemaError("Native residual cannot delete original measured station rows during QC")
    return measured


def native_route(records,key,context):
    row=records[key]
    if row["operation"]!=B or len(row["parents"])!=2 or not all(records[i]["operation"]=="source" for i in row["parents"]):
        return None
    i=int(records[row["parents"][0]]["parameters"]["source"][6:])
    f=context.sources[i].dataset.get(context.variable)
    if (f is None or f.dims!=("time","lat","lon") or f.attrs.get("temporal_semantics")!="interval_mean"
            or f.attrs.get("physical_variable")!="air_temperature"):
        return None
    b=[n for n in records.values() if n["operation"]==A and n["parents"]==[key]]
    return b[0]["parameters"].get("target_time_frequency") if len(b)==1 else None


def native_bind(context,frequency):
    from pandas.tseries.frequencies import to_offset

    original,peer=context.sources
    d,r=original.dataset,peer.dataset
    f=d[context.variable]
    windows=bounds(d,f)
    if (original.history or peer.history or context.validation_reference is not None or not _identity(r)
            or _identity(r)==_identity(d) or r.attrs.get("ecodata_resource_for")!=d.attrs.get("source_id")
            or "value" not in r or _protected(r.attrs,r.value.attrs)
            or r.attrs.get("temporal_semantics")!="interval_mean"
            or r.attrs.get("physical_definition")!=f.attrs["physical_definition"]
            or r.attrs.get("time_basis")!="UTC" or r.attrs.get("crs")!="EPSG:4326"
            or {"z","pressure","height"}&set(r.variables)
            or any(r[k].size>16384 or np.isin(np.char.lower(np.char.strip(r[k].values.astype(str))),list(_PROTECTED)).any()
                   for k in ("split","partition","dataset_split","data_role","source_role") if k in r)):
        raise SchemaError("Original interval residual needs distinct measured and modeled data on the same UTC boundaries and height")
    try:
        width=to_offset(frequency).nanos
    except (ValueError,TypeError,AttributeError):
        raise SchemaError("Original interval residual needs a bounded fixed UTC grouping") from None
    stamps=windows.astype("datetime64[ns]").astype("int64")
    span=int(stamps[-1,1]-stamps[0,0])
    step=stamps[:,1]-stamps[:,0]
    if (width<=0 or np.any(step!=step[0]) or width<=step[0] or width%step[0] or stamps[0,0]%width or span%width
            or not 2<=span//width<=96 or not np.array_equal(f.time.values,windows[:,1])):
        raise SchemaError("Original residual grouping needs contiguous native end-labeled windows on a fixed UTC clock")
    measured=station_intervals(r,f,windows)
    return replace(context,sources=(original,replace(peer,dataset=measured)),
                   parameters={**context.parameters,KEY:VERIFIED,NATIVE:True})

def public_native(graph):
    """Exactly the original model and independent original station table feeding residual first."""
    if len(graph["nodes"])!=2:
        return None
    a,b=graph["nodes"]
    if (a["algorithm"]==B and b["algorithm"]==A and graph["output"]==b["id"] and b["parents"]==[a["id"]]
            and len(a["parents"])==2 and len(set(a["parents"]))==2
            and all(root.startswith("source:") for root in a["parents"])
            and b["parameters"].get("target_time_frequency")):
        return tuple(a["parents"])
    return None
