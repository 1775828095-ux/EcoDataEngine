"""Checks for native time-to-spatial handoffs; geometry never supplies values."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.exceptions import SchemaError
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT
from .dag import DAGError
from .metpy_centre_handoff import _axes, _geometry
from .native_nearest_edk import _identity,_protected,_ROLE_LABELS,_PROTECTED
from .raster_reconstruction_task import grid_edges,_utc_declared
from .temporal_native_grid import retain_native_recovery_provenance

LINEAR="temporal.raster_linear"
PCHIP="raster_task.pchip"
BIL="spatial.regrid.bilinear"
POINTS="bridge.grid_to_points"
MAX="spatial.xarray_max"
PAIRS={BIL:"baseline.temporal_nearest",POINTS:"baseline.temporal_linear",MAX:"baseline.temporal_ffill"}
PCHIP_ROOT="_c9_live_linear_spatial_pchip_source"
SURVEY="_c9_approved_native_sampling_geometry"


def _held(ds,field):
    return (_protected(ds.attrs,field.attrs,*(a.attrs for a in field.coords.values()))
            or any(d.size>2_000_000 or np.isin(np.char.lower(np.char.strip(d.values.astype(str))),list(_PROTECTED)).any()
                   for k in _ROLE_LABELS if (d:=ds.get(k)) is not None))


def pchip_roots(records):
    roots={}
    for key,row in records.items():
        if row["operation"]!=PCHIP or len(row["parents"])!=1:continue
        a=records[row["parents"][0]]
        if a["operation"]!=LINEAR or len(a["parents"])!=1:continue
        src=records[a["parents"][0]]
        if src["operation"]=="source":roots[key]=int(src["parameters"]["source"][6:])
    return roots


def before_pchip(context,native,parent):
    grid=context.parameters.get("target_grid")
    if not isinstance(grid,xr.Dataset):
        return None  # Standalone callers retain the legacy non-resource route.
    raw=native.dataset;v=context.variable
    f=raw.get(v)
    bundle,=context.sources
    source=bundle.dataset
    out=source.get(v)
    got=parent.get("report") or {}
    if (f is None or f.dims!=("time","lat","lon") or out is None or out.dims!=f.dims
            or out.sizes["time"]!=1 or f.sizes["time"]<2 or f.size>131072 or _held(raw,f)
            or not _identity(raw) or f.attrs.get("temporal_semantics")!="instantaneous"
            or f.time.attrs.get("bounds") or f.time.encoding.get("bounds") or {"time_bounds","time_bnds"}&set(raw.variables)
            or f.time.dtype.kind!="M" or not _utc_declared(raw,f) or not _utc_declared(source,out)
            or got.get("method")!="linear" or got.get("reference_used") is not False):
        raise SchemaError("Live raster PCHIP needs one real instantaneous UTC linear result with earlier/later native anchors")
    clock=pd.DatetimeIndex(f.time.values)
    t=pd.Timestamp(out.time.values[0])
    if (clock.hasnans or not clock.is_monotonic_increasing or not clock.is_unique
            or not clock[0]<=t<=clock[-1]):
        raise SchemaError("Live raster PCHIP requires UTC bracketed by original samples; no temporal extrapolation")
    k=clock.searchsorted(t)
    new_time=t not in clock
    if new_time:
        x=f.isel(time=k-1).values
        y=f.isel(time=k).values
        frac=(t-clock[k-1])/(clock[k]-clock[k-1])
        expected=x+(y-x)*frac
    else:
        expected=f.isel(time=k).values
    actual=out.values[0]
    if (not np.isfinite([expected,actual]).all() or not np.allclose(actual,expected,rtol=1e-11,atol=1e-10)
            or not all(np.array_equal(out[d],f[d]) for d in ("lat","lon"))):
        raise SchemaError("PCHIP predecessor must provide the actual numerical UTC interpolation on the original model grid")
    geo=_geometry(grid,"Independent received UTC PCHIP geometry")
    if _identity(geo)==_identity(raw):
        raise SchemaError("Live raster PCHIP target needs an independent geometry source")
    if "time" in geo and (geo.time.ndim or not _utc_declared(geo,geo.time) or not np.array_equal(geo.time.values,out.time.values[0])):
        raise SchemaError("Live raster PCHIP target geometry must match exactly the new UTC instant")
    target=_axes(geo);origin=_axes(source)
    if (not all(np.array_equal(q,d) for q,d in zip(target,(context.target_lat,context.target_lon)))
            or any(q[0]<d[0] or q[-1]>d[-1] for q,d in zip(target,origin))):
        raise SchemaError("Live raster PCHIP target cannot extend outside the actual interpolation raster")
    if all(np.isin(q,d).all() for q,d in zip(target,origin)):
        _same("EXACT_RASTER_LINEAR_CENTRES_ALREADY_PRESENT",int(actual.size))
    return out.time.values[0],new_time


def _same(code,retained):
    reason="The actual raster already contains the exact requested values; no new information"
    raise DAGError(reason,details=dict(kind="no_new_information",skip_reason=reason,retained_input=0,
        no_operation=dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,reason=reason,
            reason_code=code,retained_values=retained,preserved_source_index=0)))


def hourly(context,operator,parent):
    if operator not in PAIRS or parent.get("algorithm")!=PAIRS[operator]:
        return context,None
    report=parent.get("report") or {}
    if report.get("native_hourly_grid") is not True or not report.get("filled",0):
        return context,None
    raw=context.sources[0].dataset
    f=raw[context.variable]
    if (_held(raw,f) or f.dims!=("time","lat","lon") or raw.attrs.get("crs")!="EPSG:4326"
            or not _identity(raw) or not _utc_declared(raw,f) or not np.isfinite(f).all()):
        raise SchemaError("Hourly spatial routing needs the actual unprotected complete timed model grids")
    if operator==POINTS:
        geometry=context.parameters.get(SURVEY)
        extra=len(context.sources)==2
        if geometry is None and extra:
            geometry=context.sources[1].dataset
        if geometry is None:
            return context,None  # Keep other signed existing point-role workflows.
        x,y=geometry.coords.get("lon"),geometry.coords.get("lat")
        if (geometry.attrs.get("crs")!="EPSG:4326" or not _identity(geometry) or _identity(geometry)==_identity(raw)
                or geometry.attrs.get("ecodata_resource_provenance")!="geometry" or geometry.data_vars
                or x is None or y is None or x.dims!=y.dims or x.ndim!=1 or not 1<=x.size<=256 or _held(geometry,x)
                or not np.isfinite([x.values,y.values]).all() or context.observations is not None
                or any(key in context.parameters for key in ("points_lat","points_lon"))):
            raise SchemaError("Hourly raster points need an independent approved geometry-only surveyed site set")
        if (not (x.min()>=f.lon.min() and x.max()<=f.lon.max() and y.min()>=f.lat.min() and y.max()<=f.lat.max())
                or len(set(zip(x.values,y.values)))!=x.size):
            raise SchemaError("Hourly raster points must be distinct and strictly supported by the actual grid")
        if "time" in geometry and (not _utc_declared(geometry,geometry.time) or
                not np.array_equal(geometry.time.values,f.time.values)):
            raise SchemaError("Hourly point geometry has a different verified UTC clock")
        if not extra:
            context=replace(context,sources=(context.sources[0],type(context.sources[0])(geometry)))
        return context,("points",f.time.values,geometry)
    geo=context.parameters.get("target_grid")
    if geo is None:
        return context,None
    geo=_geometry(geo,"Independent hourly reporting geometry",allow_area_bounds=operator==MAX)
    if "time" in geo or _identity(geo)==_identity(raw):
        raise SchemaError("Hourly reporting geometry needs an independent purely spatial footprint")
    new,old=_axes(geo),_axes(raw)
    if not all(np.array_equal(x,y) for x,y in zip(new,(context.target_lat,context.target_lon))):
        raise SchemaError("Hourly geometry labels do not match the approved destination")
    if operator==BIL:
        if any(b[0]<a[0] or b[-1]>a[-1] for a,b in zip(old,new)):
            raise SchemaError("Hourly bilinear target falls outside the actual recovered grid")
        if all(np.isin(b,a).all() for a,b in zip(old,new)):
            _same("EXACT_RECOVERED_HOURLY_CENTRES_ALREADY_PRESENT",int(f.size))
        return context,("bilinear",f.time.values,geo)
    cells=[]
    for ax in ("lat","lon"):
        x,y=grid_edges(raw,ax),grid_edges(geo,ax)
        indices=abs(x[:,None]-y[None]).argmin(0)
        if (not np.allclose(x[indices],y,rtol=0,atol=1e-10) or not np.all(np.diff(indices)>0)):
            raise SchemaError("Hourly sample maxima need complete nested native cell bins")
        cells.append(indices)
    if all(np.array_equal(a,b) for a,b in zip(old,new)):
        _same("EXACT_RECOVERED_HOURLY_BINS_ALREADY_PRESENT",int(f.size))
    return context,("max",f.time.values,cells)


def finish_hourly(context,result,stage):
    kind,clock,geometry=stage
    actual=result.data.dataset
    v=context.variable
    f=context.sources[0].dataset[v]
    out=actual[v]
    if "time" not in out.coords or not np.array_equal(out.time,clock) or not np.isfinite(out).all():
        raise SchemaError("Hourly spatial output must retain each original actual UTC label")
    if kind=="points":
        if out.dims!=("time","point") or not np.array_equal(out.lat,geometry.lat) or not np.array_equal(out.lon,geometry.lon):
            raise SchemaError("Point handoff did not preserve the approved surveyed coordinates")
        tags=dict(spatial_semantics="point_estimate",spatial_support_basis="actual hourly model-grid values sampled at surveyed points, not observations")
    elif kind=="bilinear":
        if out.dims!=("time","lat","lon") or not all(np.array_equal(out[k],geometry[k]) for k in ("lat","lon")):
            raise SchemaError("Hourly bilinear output must use the exact independent reporting lattice")
        tags=dict(spatial_semantics="grid_estimate",
                  spatial_support_basis="bilinear samples on actual hourly model estimates, not destination cell means")
    else:
        y,x=geometry
        oracle=np.maximum.reduceat(f.values[:,y[0]:y[-1],x[0]:x[-1]],y[:-1]-y[0],axis=1)
        oracle=np.maximum.reduceat(oracle,x[:-1]-x[0],axis=2)
        if out.dims!=("time","lat","lon") or not np.array_equal(out.values,oracle):
            raise SchemaError("Maxima must match actual complete source-cell sample bins")
        tags=dict(spatial_semantics="grid_estimate",spatial_statistic="sample_max",
                  spatial_support_basis="maximum of source-cell mean samples, including forward-filled estimates; not a destination areal extreme")
    tags.update(source_role="model_estimate",ecodata_resource_provenance="model_estimate",
                areal_support_status=UNVERIFIED_CENTRE_SUPPORT)
    actual.attrs.update(tags);out.attrs.update(tags)
    # Keep the original provenance under its OWN input grid, not output points/cells.
    data,prov=retain_native_recovery_provenance(context,result.data)
    original=context.sources[0].dataset
    target=data.dataset
    for axis in ("lat","lon"):
        old=original[axis].attrs.get("bounds") or original[axis].encoding.get("bounds")
        coord="recovery_source_"+axis
        label=coord+"_bounds"
        if old not in original or coord not in target.coords:
            raise SchemaError("Temporal recovery provenance lost its genuine original input cell bounds")
        edge=original[old]
        target[label]=((coord,edge.dims[1]),edge.values,dict(edge.attrs))
        target[coord].attrs={**target[coord].attrs,"bounds":label}
        target[coord].encoding={k:v for k,v in target[coord].encoding.items() if k!="bounds"}
    report={**result.report,**prov,"destination_area_statistic_verified":False,"actual_live_hourly_temporal_parent":True}
    if data.history and data.history[-1].method==result.algorithm_id:
        data=replace(data,history=data.history[:-1]+(replace(data.history[-1],parameters=report),))
    return replace(result,data=data,report=report)


def finish_pchip(context,result,proof):
    t,new_time=proof
    ds=result.data.dataset
    f=ds[context.variable]
    if f.dims!=("lat","lon") or "time" not in f.coords or not np.array_equal(f.time,t) or not np.isfinite(f).all():
        raise SchemaError("Live PCHIP must retain the numerical actual UTC interpolation snapshot")
    tags=dict(spatial_semantics="grid_estimate",source_role="model_estimate",
         ecodata_resource_provenance="model_estimate",areal_support_status=UNVERIFIED_CENTRE_SUPPORT)
    ds.attrs.update(tags);f.attrs.update(tags)
    return replace(result,report={**result.report,"actual_interior_linear_UTC_snapshot":new_time,
        "existing_UTC_snapshot_temporal_interpolation_only_selected":not new_time,
        "destination_area_statistic_verified":False,"spatial_extrapolation":False})
