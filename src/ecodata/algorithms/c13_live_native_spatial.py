"""Strict live native UTC edges: new raster centres, PM projection, or sample medians."""
from dataclasses import replace

import numpy as np
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmResult
from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import TransformRecord
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT
from . import c11_spatial_hourly as hourly
from . import hourly_min_nearest as bins
from .live_temporal_geometry import _held, _same
from .native_nearest_edk import _identity
from .metpy_centre_handoff import _geometry
from .raster_reconstruction_task import _utc_declared,grid_edges
from .temporal_native_grid import recover_checked_hourly_grid, verified_native_hourly

RNEAR="raster_task.spatial.nearest"
SELECT="bridge.select_time"
NEAR="baseline.temporal_nearest"
CLIP="raster_task.nonnegative"
MED="spatial.xarray_median"
LINEAR="baseline.temporal_linear"
KEY="_executor_native_c13_spatial_stage"
DIMS=("time","lat","lon")
PAIRS={(RNEAR,SELECT),(NEAR,CLIP),(MED,LINEAR)}


def stages(records,ctx):
    out={}
    for b,target in records.items():
        if len(target["parents"])!=1:
            continue
        a,=target["parents"];start=records[a]
        pair=(start["operation"],target["operation"])
        if pair not in PAIRS or len(start["parents"])!=1:
            continue
        node=records[start["parents"][0]]
        if node["operation"]!="source":
            continue
        idx=int(node["parameters"]["source"][6:])
        f=ctx.sources[idx].dataset.get(ctx.variable)
        if f is None or f.dims!=DIMS or (pair!=(NEAR,CLIP) and ctx.parameters.get("target_grid") is None):
            continue
        if pair==(RNEAR,SELECT) and f.sizes["time"]<3:
            continue
        out[a]=("produce",pair,idx)
        out[b]=("consume",pair,idx)
    return out


def nearest_select_grid(ctx):
    info=hourly.plan_centres(ctx)
    if info[-1].any():
        raise SchemaError("Time selection requires existing finite raster nearest epochs, not fabricated recovered hours")
    return info


def selection_guard(ctx,original,parent):
    source,=ctx.sources;d=source.dataset;f=d[ctx.variable];raw=original.dataset[ctx.variable]
    report=parent.get("report") or {}
    if (parent.get("algorithm")!=RNEAR or report.get(hourly.CENTER) is not True
            or not source.history or source.history[-1].method!=RNEAR
            or f.dims!=DIMS or not f.time.identical(raw.time) or _held(d,f) or not np.isfinite(f).all()
            or not all(f.attrs.get(k)==raw.attrs.get(k) for k in ("physical_variable","units"))):
        raise SchemaError("Time selection needs the actual live new raster-nearest locations and original model epochs")
    wanted=ctx.parameters.get("timestamps")
    if isinstance(wanted,(list,tuple)) and wanted:
        from pandas import DatetimeIndex
        try:
            parsed=DatetimeIndex(wanted)
        except (ValueError,TypeError,OverflowError):
            return
        if parsed.tz is None and np.array_equal(parsed.values,f.time.values):
            _same("LIVE_RASTER_NEAREST_UTC_LABELS_ALREADY_ALL_PRESENT",int(f.size))


def raster_snapshot_noop(ctx,parent):
    if parent.get("algorithm")!=RNEAR:
        return None
    import pandas as pd

    d=ctx.sources[0].dataset;f=d[ctx.variable];p=parent.get("report") or {}
    t=f.coords.get("time")
    wanted=ctx.parameters.get("timestamps")
    if (p.get("upstream")!="spatial.nearest" or p.get("boundary_extended_pixels")!=0
            or f.dims!=("lat","lon") or t is None or t.ndim or t.dtype.kind!="M" or np.isnat(t.values)
            or _held(d,f) or not _utc_declared(d,f) or not np.isfinite(f).all()
            or not isinstance(wanted,(list,tuple)) or len(wanted)!=1):
        return None
    try:
        clock=pd.DatetimeIndex(wanted)
    except (ValueError,TypeError,OverflowError):
        return None
    if clock.tz is None and clock.values[0]==t.values:
        return dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,
            reason="The actual live raster nearest already contains the requested UTC epoch; no new information",
            reason_code="LIVE_RASTER_NEAREST_SINGLE_UTC_ALREADY_PRESENT",preserved_source_index=0,
            retained_values=int(f.size))
    return None


def native_pm(ctx):
    src=ctx.sources[0];d=src.dataset;f=d[ctx.variable]
    hourly._regular_model(d,f,ctx)
    verified_native_hourly(ctx)
    if (src.history or not hourly._is_pm(f) or ctx.model_constraints.get("nonnegative") is not True
            or any(q is not None and not np.array_equal(d[k],q)
                   for k,q in (("lat",ctx.target_lat),("lon",ctx.target_lon)))
            or any(key in f.attrs for key in ("recovery_mask","uncertainty_variable","ancillary_variables"))):
        raise SchemaError("Native PM projection requires authorized nonnegative original physical PM2.5 and unchanged native grid")
    if (g:=ctx.parameters.get("target_grid")) is not None:
        _geometry(g,"Native PM clipping target",allow_area_bounds=True)
        if "time" in g or any(not np.array_equal(d[k],g[k]) or
                not np.array_equal(grid_edges(d,k),grid_edges(g,k)) for k in ("lat","lon")):
            raise SchemaError("Native PM clipping cannot silently replace original footprint or clock")
    return f


def clip_plan(ctx,original,parent):
    source,=ctx.sources;ds=source.dataset;f=ds[ctx.variable];v=ctx.variable
    raw=native_pm(replace(ctx,sources=(original,)))
    report=parent.get("report") or {}
    mask=ds.get(f.attrs.get("recovery_mask"))
    if (parent.get("algorithm")!=NEAR or report.get("native_hourly_grid") is not True
            or report.get("retained_values_unchanged") is not True or not source.history
            or source.history[-1].method!=NEAR or _held(ds,f)
            or f.dims!=DIMS or not all(raw[k].identical(f[k]) for k in DIMS)
            or not all(raw.attrs.get(k)==f.attrs.get(k) for k in ("physical_variable","units","spatial_semantics"))
            or not np.isfinite(f).all()):
        raise SchemaError("Native PM clipping requires actual complete same-clock original-cell nearest estimates")
    missing=np.isnan(raw.values)
    if missing.any() and (mask is None or mask.dims!=DIMS or not np.array_equal(mask.values,missing)):
        raise SchemaError("Native PM clipping requires the actual original nearest-recovery mask")
    if not np.array_equal(f.values[~missing],raw.values[~missing]):
        raise SchemaError("Native nearest has replaced real original non-missing PM values")
    if not np.any(f.values<0):
        _same("ACTUAL_RECOVERED_HOURLY_PM_ALREADY_NONNEGATIVE",int(f.size))
    return f,mask


def clip(ctx,plan):
    source,=ctx.sources;d=source.dataset;f,mask=plan
    changed=f<0
    ds=d.copy(deep=False)
    ds[f.name]=f.clip(min=0,keep_attrs=True)
    name=f.name+"__c13_clipped_pm_cells"
    if name in d:
        raise SchemaError("Native PM B refuses to overwrite earlier clipping provenance")
    ds[name]=(DIMS,changed.values.astype("uint8"))
    attrs=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
    ds.attrs.update(attrs);ds[f.name].attrs.update(attrs,nonnegative_projection_mask=name)
    retained=f.attrs.get("recovery_mask")
    sigma=ctx.parameters.get("uncertainty_variable","uncertainty")
    if (sigma!=f.name and sigma in ds and ds[sigma].dims==DIMS and
            ds[sigma].attrs.get("uncertainty_kind")=="standard_deviation"):
        x=ds[sigma]
        ds[sigma]=x.where(~changed).assign_attrs(x.attrs)
    report=dict(clipped_values=int(changed.sum()),actual_bounded_native_nearest_donors=True,
        clipped_recovered_values=int((changed&mask.astype(bool)).sum()) if mask is not None else 0,
        previous_native_recovery_mask=retained,same_actual_spatial_temporal_support=True,reference_used=False)
    rec=TransformRecord(CLIP,report,int(f.size),int(f.size))
    return AlgorithmResult(replace(source,dataset=ds,history=source.history+(rec,)),CLIP,report)


def median_raw(ctx):
    raw,geo,index,missing=bins.check_root(ctx)
    for axis,k in zip(("lat","lon"),index):
        ends=bins.grid_edges(geo,axis)
        centres=geo[axis].values
        if (not np.all(np.diff(k)>=2) or not np.allclose(ends[1:-1],(centres[:-1]+centres[1:])/2,rtol=0,atol=1e-10)
                or raw.sizes["time"]*geo.sizes["lat"]*geo.sizes["lon"]>bins._SCOPE):
            raise SchemaError("Hourly sample median needs at least 2×2 complete contributing original samples per real nested bin")
    return raw,geo,index,missing


def median_linear_plan(ctx,original,parent):
    raw,geo,(yy,xx),missing=median_raw(replace(ctx,sources=(original,)))
    source,=ctx.sources;d=source.dataset;f=d[ctx.variable]
    r=parent.get("report") or {}
    if (parent.get("algorithm")!=MED or r.get("method")!="median" or not source.history
            or source.history[-1].method!=MED or _identity(d)!=_identity(original.dataset)
            or f.dims!=DIMS or not raw.time.identical(f.time)
            or not all(np.array_equal(f[k],geo[k]) for k in ("lat","lon"))
            or not all(raw.attrs.get(k)==f.attrs.get(k) for k in ("physical_variable","units"))):
        raise SchemaError("Hourly linear must consume actual Xarray spatial medians from the original fixed model support")
    expect=np.full(f.shape,np.nan)
    good=np.flatnonzero(~missing)
    for i in range(len(yy)-1):
        for j in range(len(xx)-1):
            cells=raw.values[good,yy[i]:yy[i+1],xx[j]:xx[j+1]]
            expect[good,i,j]=np.median(cells,axis=(1,2))
    if not np.allclose(f.values,expect,atol=1e-12,rtol=0,equal_nan=True):
        raise SchemaError("Live xarray median does not match actual source-cell bins on the same UTC")
    if not missing.any():
        _same("ACTUAL_FIXED_HOURLY_MEDIANS_ALREADY_COMPLETE",int(f.size))
    tags=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate",
        spatial_semantics="grid_estimate",spatial_statistic="sample_median",areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
        spatial_support_basis="median of actual model source cell-mean samples, not an independently measured target-area statistic")
    out=xr.Dataset({f.name:f.assign_attrs({**f.attrs,**tags})},attrs={**d.attrs,**tags})
    for axis in ("lat","lon"):
        n=geo[axis].attrs.get("bounds") or geo[axis].encoding.get("bounds")
        out[n]=geo[n].variable;out[axis].attrs["bounds"]=n;out[axis].encoding.pop("bounds",None)
    return replace(ctx,sources=(replace(source,dataset=out),)),missing


def run_median_linear(ctx,missing):
    f=ctx.sources[0].dataset[ctx.variable]
    b=recover_checked_hourly_grid(ctx,"linear",LINEAR,f,f.name+"__recovered_fixed_median_samples",None)
    if not np.isfinite(b.data.dataset[f.name]).all() or b.report["filled"]!=int(missing.sum()*f.sizes["lat"]*f.sizes["lon"]):
        raise SchemaError("Fixed-bin linear did not fill exactly the true interior same-site UTC gaps")
    report={**b.report,"native_hourly_grid":False,"per_original_cell":False,
            "actual_hourly_spatial_bin_median":True,"same_fixed_bin_recovery_only":True,"destination_area_statistic_verified":False}
    return replace(b,data=replace(b.data,history=b.data.history[:-1]+(replace(b.data.history[-1],parameters=report),)),report=report)
