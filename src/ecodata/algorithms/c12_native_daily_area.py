"""One genuine native daily rain gap and a separately documented legacy area grid."""
from dataclasses import replace

import numpy as np
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmResult
from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import TransformRecord
from ecodata.spatial.regridding import uses_unverified_centre_support
from .c11_spatial_hourly import _bounded_spherical_overlap
from .live_temporal_geometry import _held, _same
from .metpy_centre_handoff import _axes, _geometry
from .native_nearest_edk import _identity
from .raster_reconstruction_task import grid_edges, overlap_weights, _utc_declared
from .station_series import _daily_units, _regular_times

A="reconstruction.daily_nearest"
B="spatial.conservative"
KEY="_executor_c12_actual_native_daily_area"
ACTUAL="actual_bounded_native_daily_nearest_area"
LIMIT=262144
DIMS=("time","lat","lon")
MODELS={"forecast","simulation","model_estimate"}


def stages(records,context):
    matched={}
    for b,row in records.items():
        if row["operation"]!=B or len(row["parents"])!=1:
            continue
        a,=row["parents"];lead=records[a]
        if lead["operation"]!=A or len(lead["parents"])!=1:
            continue
        raw=records[lead["parents"][0]]
        if raw["operation"]!="source":
            continue
        index=int(raw["parameters"]["source"][6:])
        original=context.sources[index].dataset.get(context.variable)
        if (original is not None and original.dims==DIMS
                and min(original.sizes["lat"],original.sizes["lon"])>=2
                and context.parameters.get("target_grid") is not None):
            matched[a]=("produce",index)
            matched[b]=("consume",index)
    return matched


def _names(ds):
    result={}
    for axis,limit in (("lat",90.),("lon",180.)):
        n=ds[axis].attrs.get("bounds") or ds[axis].encoding.get("bounds")
        if not n or n not in ds or ds[n].ndim!=2 or ds[n].dims[0]!=axis:
            raise SchemaError("Native daily conservative needs both actual source and destination CF area bounds")
        e=grid_edges(ds,axis)
        if np.any(np.abs(e)>limit):
            raise SchemaError("Native daily area bounds fall outside WGS84 support")
        result[axis]=(n,e)
    return result


def prepare(context):
    ds=context.sources[0].dataset; f=ds[context.variable]
    cutoff=context.parameters.get("max_gap_days",1)
    if (context.sources[0].history or not _identity(ds) or _held(ds,f)
            or ds.attrs.get("source_role") not in MODELS
            or f.attrs.get("source_role",ds.attrs.get("source_role")) not in MODELS
            or f.dtype.kind!="f" or f.dims!=DIMS or set(f.coords)!=set(DIMS)
            or ds.attrs.get("crs")!="EPSG:4326" or not _utc_declared(ds,f) or f.size>LIMIT or not 3<=len(f.time)<=512
            or f.attrs.get("spatial_semantics")!="cell_mean" or uses_unverified_centre_support(ds,f.name)
            or f.attrs.get("physical_variable")!="precipitation_amount" or f.attrs.get("units")!="mm/day"
            or f.attrs.get("temporal_semantics") not in {"accumulation","interval_total"}
            or not f.attrs.get("physical_definition") or type(cutoff) is not int or cutoff!=1
            or context.observations is not None or context.auxiliaries
            or any(context.parameters.get(k) is not None for k in ("verified_station_target","paired_target",
                 "target_time_frequency","raster_target_times","timestamps"))
            or any(f.attrs.get(k) for k in ("recovery_mask","ancillary_variables","uncertainty_variable"))
            or ds.attrs.get("processing_stage") or any(n!=f.name and z.dims==f.dims for n,z in ds.data_vars.items())):
        raise SchemaError("Verified daily nearest needs original unprotected model rain with actual native area, UTC, physical unit and one-day bounded gaps")
    _axes(ds)
    axes=_names(ds)
    clk=_regular_times(ds,f,np.timedelta64(1,"D"))
    name,bounds,scale,offset=_daily_units(ds,f,"mm/day",clk)
    bt=bounds.values
    if ((scale,offset)!=(1,0) or not np.array_equal(bt[:,0],bt[:,0].astype("datetime64[D]"))
            or not (np.array_equal(clk,bt[:,0]) or np.array_equal(clk,bt[:,1]))):
        raise SchemaError("Daily area repair needs real midnight-to-midnight UTC days, not centered or inferred windows")
    data=f.values; mask=np.isnan(data);missing=mask.all(axis=(1,2))
    if (np.isinf(data).any() or (data[~mask]<0).any() or not np.array_equal(missing,mask.any(axis=(1,2)))
            or missing[0] or missing[-1] or np.any(missing[:-1]&missing[1:])):
        raise SchemaError("Only isolated wholly missing original UTC days between finite nonnegative native model rain are bracketed")
    return f,axes,name,bounds,missing


def project(context,proof):
    f,_,_,_,missing=proof
    src=context.sources[0];d=src.dataset
    result=f.values.copy()
    # One isolated interior daily timestamp is equidistant from its known
    # neighbours: the existing SciPy nearest kernel breaks ties to the left.
    wanted=np.flatnonzero(missing)
    result[wanted]=result[wanted-1]
    ds=d.copy(deep=False); ds[f.name]=f.copy(data=result)
    marker=f.name+"__c12_original_missing_daily_cell"
    ds[marker]=(DIMS,np.broadcast_to(missing[:,None,None],f.shape).astype("uint8"))
    tags=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate",spatial_semantics="cell_mean")
    ds.attrs.update(tags);ds[f.name].attrs.update(tags,recovery_mask=marker)
    report={ACTUAL:True,"method":"nearest","native_daily_gap_count":len(wanted),"equidistant_donor":"earlier",
            "reference_used":False,"obs_not_modified":True,"native_area_footprint_preserved":True}
    rec=TransformRecord(A,report,int(f.size),int(f.size))
    return AlgorithmResult(replace(src,dataset=ds,history=src.history+(rec,)),A,report)


def plan_consumer(context,native,receipt):
    src=context.sources[0];d=src.dataset; v=context.variable;f=d[v]
    raw,axes,time_name,tb,missing=prepare(replace(context,sources=(native,)))
    r=receipt.get("report") or {}
    mask=d.get(f.attrs.get("recovery_mask"))
    known=np.flatnonzero(~missing); gaps=np.flatnonzero(missing)
    if (receipt.get("algorithm")!=A or r.get(ACTUAL) is not True or not src.history
            or src.history[-1].method!=A or not _identity(d)==_identity(native.dataset)
            or any(not np.array_equal(d[k],native.dataset[k]) for k in (*DIMS,time_name))
            or any(not np.array_equal(d[x],native.dataset[x]) for x,_ in axes.values())
            or not np.isfinite(f).all() or not np.array_equal(f.values[known],raw.values[known])
            or not np.array_equal(f.values[gaps],raw.values[gaps-1])
            or mask is None or not np.array_equal(mask.values,np.broadcast_to(missing[:,None,None],f.shape))):
        raise SchemaError("Conservative weighting requires the actual separate completed original daily-nearest area and unchanged known values")
    g=_geometry(context.parameters.get("target_grid"),"Independent native daily area target",allow_area_bounds=True)
    q=_axes(g); dst=_names(g)
    if ("time" in g or _identity(g)==_identity(d) or len(f.time)*len(q[0])*len(q[1])>LIMIT
            or any(not np.array_equal(x,y) for x,y in zip(q,(context.target_lat,context.target_lon)))):
        raise SchemaError("Legacy conservative needs a distinct complete physical target footprint, not extra predictor values")
    if all(np.array_equal(axes[k][1],dst[k][1]) for k in axes):
        _same("NATIVE_DAILY_AREA_ALREADY_PRESENT",int(f.size))
    weights=tuple(overlap_weights(axes[k][1],dst[k][1],latitude=k=="lat") for k in ("lat","lon"))
    return f,g,time_name,tb,mask,axes,dst,weights


def run_conservative(context,proof):
    src=context.sources[0];f,g,time_name,tb,mask,original,dest,(wy,wx)=proof;v=f.name
    values=np.empty((len(f.time),g.sizes["lat"],g.sizes["lon"]),dtype=float)
    for i,plane in enumerate(f.values):
        values[i]=_bounded_spherical_overlap(plane,wy,wx)
    if not np.isfinite(values).all() or (values<0).any():
        raise SchemaError("Legacy native daily area weighting could not preserve a finite nonnegative amount")
    attrs=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate",
               spatial_semantics="cell_mean",spatial_support_basis="spherical overlap of original modeled rain areas")
    ds=xr.Dataset({v:(DIMS,values,{**f.attrs,**attrs}),time_name:tb.variable},
                   coords=dict(time=f.time,lat=g.lat,lon=g.lon),attrs={**src.dataset.attrs,**attrs})
    ds.time.attrs["bounds"]=time_name;ds.time.encoding.pop("bounds",None)
    for key,(n,_) in dest.items():
        ds[n]=g[n].variable
        ds[key].attrs["bounds"]=n;ds[key].encoding.pop("bounds",None)
    name=v+"__native_daily_area_recovery"
    m=mask.rename({"lat":"recovery_source_lat","lon":"recovery_source_lon"})
    ds[name]=m.assign_attrs(provenance="original estimated rain cells, not the target-footprint mask")
    for ax,(n,_) in original.items():
        b=src.dataset[n]
        coord="recovery_source_"+ax
        new=coord+"_bounds"
        ds[new]=((coord,b.dims[1]),b.values,dict(b.attrs))
        ds[coord].attrs["bounds"]=new;ds[coord].encoding.pop("bounds",None)
    ds[v].attrs.pop("recovery_mask",None);ds[v].attrs["native_temporal_recovery_provenance"]=name
    report=dict(declared_actual_legacy_area=True,actual_spherical_overlap=True,actual_native_daily_bounds=True,
                source_model_only=True,reference_used=False,retained_original_area_temporal_mask=name)
    rec=TransformRecord(B,report,int(f.size),int(ds[v].size))
    return AlgorithmResult(replace(src,dataset=ds,history=src.history+(rec,)),B,report)
