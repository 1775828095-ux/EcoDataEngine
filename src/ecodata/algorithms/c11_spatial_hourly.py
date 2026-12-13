"""Exact live handoffs on explicitly documented original UTC model supports."""
from dataclasses import replace

import numpy as np
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmResult
from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import TransformRecord
from ecodata.engines.units import UnitEngine
from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT
from .live_temporal_geometry import _held, _same
from .metpy_centre_handoff import _axes, _geometry, _checked_clock
from .native_nearest_edk import _identity
from .pressure_plane import _pressure_axes, _verified_values
from .raster_reconstruction_task import _utc_declared, grid_edges, overlap_weights
from .temporal_native_grid import retain_native_recovery_provenance, verified_native_hourly

RN="raster_task.nonnegative"
SN="constraint.series_nonnegative"
PM="mass_concentration_of_pm2p5_ambient_aerosol_in_air"
PRESS="vertical.metpy"
PCHIP="raster_task.pchip"
CUBIC="reconstruction.grid_gap_cubic"
RNEAR="raster_task.spatial.nearest"
FILL="baseline.temporal_ffill"
LINEAR="baseline.temporal_linear"
NEAR="baseline.temporal_nearest"
MIN="spatial.xarray_min"
CONS="spatial.regrid.conservative"
KEY="_executor_cycle011_verified_stage"
CENTER="actual_original_utc_independent_raster_centres"
AREA="actual_recovered_hourly_conservative_areas"
LIMIT=262144
DIMS=("time","lat","lon")
AREA_PAIRS=frozenset({(LINEAR,MIN),(NEAR,CONS),(LINEAR,CONS),(NEAR,MIN)})
_MODEL=frozenset({"forecast","simulation","model_estimate"})


def compiled(records, context):
    accepted={(PRESS,FILL),(RN,PRESS),(RNEAR,LINEAR),(RNEAR,NEAR),(SN,RNEAR)} | AREA_PAIRS
    stages={}
    for k,b in records.items():
        if len(b["parents"])!=1:
            continue
        p,=b["parents"]; a=records[p]
        pair=(a["operation"],b["operation"])
        if pair not in accepted or len(a["parents"])!=1:
            continue
        root=records[a["parents"][0]]
        if root["operation"]!="source":
            continue
        index=int(root["parameters"]["source"][6:])
        f=context.sources[index].dataset.get(context.variable)
        if f is None or (f.ndim!=4 if pair in {(PRESS,FILL),(RN,PRESS)} else f.dims!=DIMS):
            continue
        stages[p]=("produce",pair,index)
        stages[k]=("consume",pair,index)
    return stages


def _regular_model(ds,f,context):
    if (not _identity(ds) or _held(ds,f) or ds.attrs.get("crs")!="EPSG:4326"
            or ds.attrs.get("source_role") not in _MODEL
            or f.attrs.get("source_role",ds.attrs.get("source_role")) not in _MODEL
            or f.attrs.get("temporal_semantics")!="instantaneous"
            or not f.attrs.get("units") or not f.attrs.get("physical_variable")
            or f.dtype.kind!="f" or f.size>LIMIT or f.sizes.get("time",0)<3
            or f.sizes["time"]>512 or set(f.coords)!=set(f.dims)
            or f.time.dtype.kind!="M" or not _utc_declared(ds,f) or np.isnat(f.time.values).any()
            or not np.all(np.diff(f.time.values)==np.timedelta64(1,"h"))
            or {"time_bounds","time_bnds"} & set(ds.variables) or f.time.attrs.get("bounds") or f.time.encoding.get("bounds")
            or context.observations is not None or context.auxiliaries
            or context.parameters.get("target_time_frequency") not in (None,"h","1h","1H")
            or any(context.parameters.get(k) is not None for k in (
                "verified_station_target","paired_target","raster_target_times","timestamps","raster_successor_target_timestamps"))):
        raise SchemaError("This live edge needs an original unprotected physical model on regular actual UTC hours, not held rows, stations or intervals")
    UnitEngine.parse(f.attrs["units"])
    _axes(ds)


def _whole_hours(f):
    data=f.values
    if np.isinf(data).any():
        raise SchemaError("Infinite values are invalid, not missing hours")
    flat=np.isnan(data.reshape(len(f.time),-1))
    gaps=flat.all(axis=1)
    if (not np.array_equal(flat.any(axis=1),gaps) or gaps[0] or gaps[-1]
            or np.any(gaps[:-2]&gaps[1:-1]&gaps[2:])):
        raise SchemaError("Only complete surrounding donors and up to two bracketed wholly missing UTC frames are supported")
    return gaps


def _pressure(ds,f,context):
    axes=_pressure_axes(f)
    if len(axes)!=1 or f.dims!=("time",axes[0].name,"lat","lon") or f.attrs.get("spatial_semantics") not in {"cell_mean","grid_estimate"}:
        raise SchemaError("These stages require actual pressure profiles, not a surface raster promoted to vertical layers")
    p=axes[0]
    original=_verified_values(p)
    if not 2<=original.size<=64 or not (np.all(np.diff(original)>0) or np.all(np.diff(original)<0)):
        raise SchemaError("Need original monotonic model pressure units and at least two actual levels")
    _regular_model(ds,f,context)
    return p


def pressure_for_ffill(context,plugin):
    src=context.sources[0];d=src.dataset;f=d[context.variable]
    p=_pressure(d,f,context)
    if src.history:
        raise SchemaError("Pressure predecessor needs the actual original native model profiles")
    _,orig,levels,_=plugin._levels(context)
    if levels.size!=1 or levels[0] in orig:
        raise SchemaError("Pressure-to-ffill expects one genuinely interpolated named pressure inside the source profile")
    _whole_hours(f)
    # Native MetPy preserves the 4-D time/pressure structure and can leave an
    # entire absent sounding epoch missing. It must not invent pressure values.
    return p.name


def plan_pressure_fill(context,native,receipt):
    src=context.sources[0];d=src.dataset;f=d[context.variable]
    report=receipt.get("report") or {}
    axes=_pressure_axes(f)
    raw=native.dataset[context.variable]
    if (receipt.get("algorithm")!=PRESS or report.get("method")!="interpolation"
            or len(axes)!=1 or f.dims!=("time",axes[0].name,"lat","lon") or axes[0].size!=1
            or not src.history or src.history[-1].method!=PRESS
            or not np.array_equal(f.time,raw.time) or not _identity(d)==_identity(native.dataset)
            or not all(np.array_equal(f[k],raw[k]) for k in ("lat","lon"))
            or not all(f.attrs.get(k)==raw.attrs.get(k) for k in ("physical_variable","units"))
            or axes[0].attrs.get("units")!=report.get("output_unit")):
        raise SchemaError("Pressure forward-fill needs the actual live MetPy pressure and matching original UTC")
    _regular_model(d,f,context)
    missing=_whole_hours(f)
    if not np.array_equal(missing,_whole_hours(raw)):
        raise SchemaError("Only genuine original whole missing UTC profiles may be forward-filled")
    if not missing.any():
        _same("EXACT_LIVE_METPY_PRESSURE_HOURS_ALREADY_COMPLETE",int(f.size))
    return f,missing


def _is_pm(f):
    return (f.attrs.get("physical_variable")==PM and UnitEngine().equivalent(f.attrs.get("units",""),"ug/m3"))


def check_native_producer(context,pair):
    # Refuse protected original inputs BEFORE either temporal recovery or
    # Series clipping. Current raw numeric gates are not a source-role proof.
    if context.parameters.get("target_grid") is None:
        return
    bundle=context.sources[0];ds=bundle.dataset;f=ds[context.variable]
    _regular_model(ds,f,context)
    if bundle.history:
        raise SchemaError("A live exact edge requires the original unprotected model provider")
    if pair[0] in {LINEAR,NEAR}:
        verified_native_hourly(context)
    elif not _is_pm(f):
        raise SchemaError("This Series clipping to raster-nearest scope requires physically typed modeled PM2.5 mass units")


def plan_pressure_clip(context):
    src=context.sources[0];d=src.dataset;f=d[context.variable]
    p=_pressure(d,f,context)
    if (src.history or not _is_pm(f) or context.model_constraints.get("nonnegative") is not True
            or not np.isfinite(f).all()
            or any(q is not None and not np.array_equal(d[k],q)
                for k,q in (("lat",context.target_lat),("lon",context.target_lon)))):
        raise SchemaError("Raster pressure clip requires authorized original modeled PM2.5 mass units and unchanged physical grid/pressure/UTC")
    if any(v.dims==f.dims and k!=context.variable for k,v in d.data_vars.items()):
        raise SchemaError("Raster pressure clip refuses unreviewed additional data on the physical cube")
    return f,p


def clip_pressure(context,plan):
    f,p=plan
    src=context.sources[0]
    ds=src.dataset.copy(deep=False)
    ds[f.name]=f.clip(min=0,keep_attrs=True)
    meta=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
    ds.attrs.update(meta);ds[f.name].attrs.update(meta)
    report=dict(actual_native_pressure_raster_clip=True,clipped_values=int((f<0).sum()),pressure_axis=p.name,
        native_pressure_unit=p.attrs["units"],native_pressure_levels=p.values.tolist(),
        no_spatial_or_UTC_resampling=True,reference_used=False)
    rec=TransformRecord(RN,report,int(f.size),int(f.size))
    return AlgorithmResult(replace(src,dataset=ds,history=src.history+(rec,)),RN,report)


def check_clip_metpy(context,native,receipt,plugin):
    bundle=context.sources[0];d=bundle.dataset;f=d[context.variable]
    raw=native.dataset[context.variable]
    proof=receipt.get("report") or {}
    p=_pressure(d,f,context)
    _,orig,wanted,_=plugin._levels(context)
    if (receipt.get("algorithm")!=RN or proof.get("actual_native_pressure_raster_clip") is not True
            or not bundle.history or bundle.history[-1].method!=RN or not _is_pm(f)
            or not all(np.array_equal(f[k],raw[k]) for k in f.dims)
            or f[p.name].attrs["units"]!=raw[p.name].attrs["units"]
            or not np.array_equal(f.values,np.maximum(raw.values,0))
            or not any(t not in orig for t in wanted)):
        raise SchemaError("MetPy needs actual native raster clipping and new physical pressure samples, not a detached or surface grid")


def _centres(context,f):
    d=context.sources[0].dataset
    g=_geometry(context.parameters.get("target_grid"),"Independently declared raster nearest centres")
    if ("time" in g or _identity(g)==_identity(d)
            or context.parameters.get("target_spatial_semantics") in ("cell_mean","flux")
            or context.model_constraints.get("target_spatial_semantics") in ("cell_mean","flux")):
        raise SchemaError("Hourly raster nearest needs separate geometry alone, not measured values, UTC replacement or an area request")
    dest=_axes(g); native=_axes(d)
    if (len(f.time)*len(dest[0])*len(dest[1])>LIMIT
            or any(not np.array_equal(q,c) or q[0]<a[0] or q[-1]>a[-1]
                   for q,a,c in zip(dest,native,(context.target_lat,context.target_lon)))):
        raise SchemaError("Hourly raster-nearest centres cannot go outside the actual in-domain raster")
    if all(np.isin(q,a).all() for q,a in zip(dest,native)):
        _same("HOURLY_RASTER_NEAREST_CENTRES_ALREADY_PRESENT",int(f.size))
    return g,dest


def plan_centres(context,*,native=None,parent=None):
    src=context.sources[0];d=src.dataset;f=d[context.variable]
    if f.dims!=DIMS or f.attrs.get("spatial_semantics") not in {"cell_mean","grid_estimate"}:
        raise SchemaError("Real hourly raster nearest requires a true original lat/lon grid, not a snapshot or stations")
    _regular_model(d,f,context)
    if native is None:
        if src.history:
            raise SchemaError("Native hourly raster nearest requires the original identified forecast")
    else:
        raw=native.dataset[context.variable]
        if (_held(native.dataset,raw) or not _is_pm(f) or receipt_method(parent)!=SN
                or not src.history or src.history[-1].method!=SN
                or (parent.get("report") or {}).get("clipped_values",0)<1
                or not all(np.array_equal(f[k],raw[k]) for k in f.dims)
                or not np.array_equal(f.values,np.maximum(raw.values,0)) or not np.isfinite(f).all()):
            raise SchemaError("PM raster nearest requires the live native grid from actual explicit Series clipping, not a detached or measured table")
    g,dest=_centres(context,f)
    gaps=_whole_hours(f)
    return f,g,dest,gaps


def receipt_method(parent):
    return (parent or {}).get("algorithm")


def raster_centres(context,plugin,plan):
    src=context.sources[0];d=src.dataset;v=context.variable
    f,g,q,gaps=plan
    values=np.full((len(f.time),len(q[0]),len(q[1])),np.nan)
    for i in np.flatnonzero(~gaps):
        snap=d.isel(time=int(i))
        r=plugin.run(replace(context,sources=(replace(src,dataset=snap),)))
        p=r.data.dataset
        if (p[v].dims!=("lat","lon") or r.report.get("boundary_extended_pixels")!=0
                or not np.isfinite(p[v]).all() or not np.array_equal(p.time,f.time.values[i])
                or not all(np.array_equal(p[k],g[k]) for k in ("lat","lon"))):
            raise SchemaError("Each true observed-clock raster pass must use actual donor values at the exact new centres without extension")
        values[i]=p[v].values
    tags=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate",
        spatial_semantics="grid_estimate",areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
        spatial_support_basis="per-UTC nearest centre samples; not new destination area means")
    ds=xr.Dataset({v:(DIMS,values,{**f.attrs,**tags})},coords=dict(time=f.time,lat=g.lat,lon=g.lon),attrs={**d.attrs,**tags})
    ds[v].attrs.pop("recovery_mask",None)
    report={CENTER:True,"known_UTC_frames_with_nearest":int((~gaps).sum()),"unfilled_UTC_frames":int(gaps.sum()),
            "no_boundary_extension":True,"source_model_role":d.attrs["source_role"],"geometry_id":_identity(g),
            "actual_series_nonnegative_donors_used":bool(src.history and src.history[-1].method==SN)}
    rec=TransformRecord(RNEAR,report,int(f.size),int(ds[v].size))
    return AlgorithmResult(replace(src,dataset=ds,history=src.history+(rec,)),RNEAR,report)


def plan_centre_fill(context,native,receipt):
    src=context.sources[0];d=src.dataset;f=d[context.variable]
    raw=native.dataset[context.variable]
    if (receipt_method(receipt)!=RNEAR or (receipt.get("report") or {}).get(CENTER) is not True
            or not src.history or src.history[-1].method!=RNEAR or not np.array_equal(f.time,raw.time)
            or not all(f.attrs.get(k)==raw.attrs.get(k) for k in ("units","physical_variable"))):
        raise SchemaError("Time recovery needs the actual changed raster-nearest centres on their original UTC slots")
    _regular_model(d,f,context)
    missing=_whole_hours(f)
    if not np.array_equal(missing,_whole_hours(raw)):
        raise SchemaError("Time recovery cannot replace a clock or add fabricated missing slots")
    if not missing.any():
        _same("EXACT_LIVE_RASTER_NEAREST_HOURS_ALREADY_COMPLETE",int(f.size))
    return f,missing


def fill_same_live_field(context,identifier,plan):
    src=context.sources[0];d=src.dataset;f,gaps=plan
    method=identifier.removeprefix("baseline.temporal_")
    vals=f.values.copy()
    indices=np.arange(len(gaps))
    known=indices[~gaps];missing=indices[gaps]
    right=known[np.searchsorted(known,missing)]
    left=known[np.searchsorted(known,missing)-1]
    if method=="linear":
        w=((missing-left)/(right-left)).reshape((-1,)+(1,)*(f.ndim-1))
        vals[missing]=vals[left]+(vals[right]-vals[left])*w
    elif method=="nearest":
        vals[missing]=vals[np.where(missing-left<=right-missing,left,right)]
    elif method=="ffill":
        vals[missing]=vals[left]
    else:
        raise SchemaError("Unsupported bounded native hourly reconstruction")
    ds=d.copy(deep=False)
    ds[f.name]=f.copy(data=vals)
    name=f.name+"__c11_originally_missing_utc"
    # Broadcast a *known whole-frame* mask, not a separately produced
    # retrospective observation. Existing native values remain identical.
    ds[name]=(f.dims,np.broadcast_to(gaps.reshape((-1,)+(1,)*(f.ndim-1)),f.shape).astype("uint8"))
    ds[f.name].attrs.update(recovery_mask=name,source_role="model_estimate",ecodata_resource_provenance="model_estimate")
    ds.attrs.update(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
    report=dict(method=method,actual_native_live_parent_used=src.history[-1].method,
        bounded_bracketed_original_utc_frames=len(missing),no_temporal_or_spatial_extrapolation=True,
        unchanged_finite_originals=True,new_values=int(ds[name].sum()),reference_used=False)
    rec=TransformRecord(identifier,report,int(f.size),int(f.size))
    return AlgorithmResult(replace(src,dataset=ds,history=src.history+(rec,)),identifier,report)


def pchip_noop(context,parent):
    if receipt_method(parent)!=PCHIP or context.parameters.get("grid_gap_recovery") is not True:
        return None
    src=context.sources[0]; d=src.dataset; f=d[context.variable]
    p=parent.get("report") or {}
    if (f.dims!=("lat","lon") or set(f.coords)!={"time","lat","lon"} or f.size>LIMIT
            or p.get("backend")!="SciPy PCHIP" or not _identity(d) or _held(d,f)
            or d.attrs.get("crs")!="EPSG:4326" or f.time.dims or f.time.dtype.kind!="M"
            or np.isnat(f.time.values) or not _utc_declared(d,f) or not np.isfinite(f).all()
            or not f.attrs.get("units") or not f.attrs.get("physical_variable")):
        return None
    time=f.time
    if f.attrs.get("temporal_semantics") in {"interval_mean","mean","interval_total","accumulation"}:
        from .unchanged_time_support import _matches_time_coordinate
        n=time.attrs.get("bounds") or time.encoding.get("bounds")
        if n not in d or not _matches_time_coordinate(time,d[n]):
            raise SchemaError("Complete PCHIP cannot replace UTC interval support without real bounds")
    elif f.attrs.get("temporal_semantics")!="instantaneous" or time.attrs.get("bounds") or time.encoding.get("bounds"):
        return None
    _axes(d)
    if (any(q is not None and not np.array_equal(f[k],q) for k,q in (
            ("lat",context.target_lat),("lon",context.target_lon)))
            or any(context.parameters.get(k) is not None for k in (
                "raster_target_times","raster_successor_target_timestamps","timestamps","target_time_frequency"))
            or context.model_constraints.get("target_spatial_semantics") in ("cell_mean","flux")):
        raise SchemaError("A complete PCHIP raster cannot substitute for a different spatial support or UTC request")
    if (g:=context.parameters.get("target_grid")) is not None:
        _checked_clock(_geometry(g,"PCHIP recovery geometry"),f)
        if any(not np.array_equal(g[k],f[k]) for k in ("lat","lon")):
            raise SchemaError("A complete PCHIP raster cannot substitute for a different spatial support")
    return dict(reason="Actual complete PCHIP raster has no remaining cubic holes",status="SKIPPED_NO_NEW_INFORMATION",
        reason_code="COMPLETE_LIVE_PCHIP_NO_CUBIC_HOLE",preserved_source_index=0,cells_to_reconstruct=0,
        executed=False,kept_values=int(f.size))


def area_stage(context,native,parent,operator):
    expected=receipt_method(parent)
    src=context.sources[0];d=src.dataset;f=d[context.variable]
    raw=native.dataset[context.variable]
    g0=context.parameters.get("target_grid")
    if (g0 is None or raw.dims!=DIMS or (expected,operator) not in AREA_PAIRS
            or (parent.get("report") or {}).get("native_hourly_grid") is not True):
        return None  # Scope does not change legacy non-area/other input contracts.
    _regular_model(d,f,context)
    _regular_model(native.dataset,raw,context)
    verified_native_hourly(replace(context,sources=(native,)))
    g=_geometry(g0,"Separately approved fixed area/bin grid",allow_area_bounds=True)
    q=_axes(g)
    if ("time" in g or _identity(g)==_identity(d) or not np.array_equal(f.time,raw.time)
            or not np.isfinite(f).all()
            or not src.history or src.history[-1].method!=expected
            or not all(np.array_equal(f[k],raw[k]) for k in ("lat","lon"))
            or not all(f.attrs.get(k)==raw.attrs.get(k) for k in ("units","physical_variable"))
            or not all(np.array_equal(u,v) for u,v in zip(q,(context.target_lat,context.target_lon)))
            or len(f.time)*len(q[0])*len(q[1])>LIMIT):
        raise SchemaError("Native-hourly area/bin stage needs actual recovered values and the separate complete declared lattice")
    bounds={};operators=[];bins=[];changed=False
    for k,limit in (("lat",90),("lon",180)):
        u,w=grid_edges(d,k),grid_edges(g,k)
        if np.any(abs(w)>limit):
            raise SchemaError("Declared target footprint is outside its WGS84 domain")
        changed=changed or not np.array_equal(u,w)
        bounds[k]=g[k].attrs.get("bounds") or g[k].encoding.get("bounds")
        if operator==MIN:
            z=np.clip(np.searchsorted(u,w),0,len(u)-1)
            left=np.maximum(z-1,0)
            ix=np.where(abs(u[z]-w)<abs(u[left]-w),z,left)
            if (not np.allclose(u[ix],w,rtol=0,atol=1e-10) or np.any(np.diff(ix)<1)
                    or not np.allclose(w[1:-1],(g[k].values[:-1]+g[k].values[1:])/2,rtol=0,atol=1e-10)):
                raise SchemaError("Sample minimum needs real completely supported fixed bins matched to backend bin edges")
            bins.append(ix)
        else:
            operators.append(overlap_weights(u,w,latitude=k=="lat"))
    if not changed:
        _same(("ACTUAL_HOURLY_AREA_ALREADY_PRESENT" if operator==CONS else "ACTUAL_HOURLY_MIN_BINS_ALREADY_PRESENT"),int(f.size))
    return f,g,bounds,tuple(operators),bins


def _original_bounds(context,finished,f):
    d=context.sources[0].dataset
    for key in ("lat","lon"):
        dest="recovery_source_"+key
        if dest not in finished.coords:
            continue
        src=f[key].attrs.get("bounds") or f[key].encoding.get("bounds")
        name=dest+"_bounds"
        b=d[src]
        finished[name]=((dest,b.dims[1]),b.values,dict(b.attrs))
        out=finished[dest]
        out.attrs={**out.attrs,"bounds":name}
        out.encoding={k:v for k,v in out.encoding.items() if k!="bounds"}


def _bounded_spherical_overlap(frame,y,x):
    # Both real grids can be small while a *mixed* old-row/new-column
    # lattice is large (or the reverse). Choose order before allocating
    # either dense temporary. One-step weights remain sparse throughout.
    lat_first=y.shape[0]*x.shape[1]
    lon_first=y.shape[1]*x.shape[0]
    if min(lat_first,lon_first)>LIMIT:
        raise SchemaError("Conservative overlap exceeds the bounded mixed-axis work tile")
    if lat_first<=lon_first:
        return (x@(y@frame).T).T
    return y@(x@frame.T).T


def finish_area(context,plugin,plan,result=None):
    f,g,names,weights,bins=plan
    v=f.name;src=context.sources[0];d=src.dataset
    if result is None:
        y,x=weights
        out=np.empty((len(f.time),y.shape[0],x.shape[0]),dtype=np.result_type(f.dtype,np.float64))
        for i,frame in enumerate(f.values):
            out[i]=_bounded_spherical_overlap(frame,y,x)
        ds=xr.Dataset({v:(DIMS,out,dict(f.attrs))},coords=dict(time=f.time,lat=g.lat,lon=g.lon),attrs=dict(d.attrs))
        tags=dict(spatial_semantics="cell_mean",spatial_support_basis="actual spherical overlap of original physical modeled cell means")
        proof={AREA:True,"destination_area_support_verified":True,"includes_flagged_temporal_model_estimates":bool(f.attrs.get("recovery_mask"))}
    else:
        ds=result.data.dataset
        y,x=bins
        values=f.values[:,y[0]:y[-1],x[0]:x[-1]]
        expected=np.minimum.reduceat(np.minimum.reduceat(values,y[:-1]-y[0],axis=1),x[:-1]-x[0],axis=2)
        if not np.array_equal(ds[v],expected):
            raise SchemaError("Backend minimum must match actual complete original cell samples in precisely these bins")
        tags=dict(spatial_semantics="grid_estimate",spatial_statistic="sample_min",areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
                  spatial_support_basis="minimum of contributing source cell-mean samples, not a true minimum throughout destination area")
        proof={**result.report,"verified_actual_hourly_sample_min":True,"destination_area_statistic_verified":False}
    if (ds[v].dims!=DIMS or not np.array_equal(ds.time,f.time) or not np.isfinite(ds[v]).all()
            or any(not np.array_equal(ds[k],g[k]) for k in ("lat","lon"))):
        raise SchemaError("Spatial result must retain the UTC axis and exact declared destination footprint")
    tags.update(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
    ds.attrs.update(tags)
    ds[v].attrs.update(tags)
    for k,n in names.items():
        ds[n]=g[n].variable
        ds[k].attrs={**ds[k].attrs,"bounds":n}
        ds[k].encoding={a:b for a,b in ds[k].encoding.items() if a!="bounds"}
    bundle,retained=retain_native_recovery_provenance(context,replace(src,dataset=ds))
    _original_bounds(context,bundle.dataset,f)
    report={**proof,**retained,"actual_original_UTC_hours":len(f.time),"destination_geometry_id":_identity(g),"reference_used":False}
    rec=TransformRecord(plugin.spec.id,report,int(f.size),int(ds[v].size))
    return AlgorithmResult(replace(bundle,history=src.history+(rec,)),plugin.spec.id,report)
