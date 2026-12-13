"""Exact native hourly raster producers; original hours and model estimates stay distinct."""

import numpy as np
import xarray as xr

from .native_nearest_edk import _identity
from .native_preprocessed_ratio import _held
from .station_series import _regular_times,_same_station
from .raster_reconstruction_task import _utc_declared,grid_edges

NONNEG="raster_task.nonnegative"
IDW="raster_task.fusion.idw"
EDK="fusion.kriging_edk"
NATIVE_EDK="actual_independent_same_utc_edk_fits"
MEDIAN="spatial.xarray_median"
MAX="spatial.xarray_max"
MEAN="spatial.xarray_mean"
FFILL="baseline.temporal_ffill"
HOUR_MEDIAN="baseline.temporal_hour_median"
KNN="baseline.temporal_calendar_knn"
PARTICULATE="mass_concentration_of_pm2p5_ambient_aerosol_in_air"
KEY="_c8_native_hourly_raster_successor"
NATIVE_PROJECTION="native_hourly_pm_projection_original_clock"
NATIVE_IDW="native_hourly_idw_original_clock"
NATIVE_MEDIAN="native_hourly_median_original_clock"
NATIVE_MAX="native_hourly_max_original_clock"
NATIVE_MEAN="native_hourly_mean_original_clock"
ALLOWED={NONNEG:{FFILL,KNN,"baseline.temporal_nearest"},IDW:{HOUR_MEDIAN,FFILL},MEDIAN:{KNN},MAX:{HOUR_MEDIAN},MEAN:{FFILL}}
LABELS={EDK:NATIVE_EDK,NONNEG:NATIVE_PROJECTION,IDW:NATIVE_IDW,MEDIAN:NATIVE_MEDIAN,MAX:NATIVE_MAX,MEAN:NATIVE_MEAN}
ORIGINS={"forecast","simulation","model"}
LIMIT=262_144


def infer(records,key,ctx):
    if (records[key]["operation"] not in ALLOWED or len(records[key]["parents"])!=1
            or records[records[key]["parents"][0]]["operation"]!="source"):
        return None
    producer=records[key]["operation"]
    if producer in {MAX,MEAN} and records[key]["parameters"]:
        return None  # This exact recipe is unparameterized.
    root=records[records[key]["parents"][0]]["parameters"]["source"]
    f=ctx.sources[int(root[6:])].dataset.get(ctx.variable)
    if f is None or f.dims!=("time","lat","lon") or len(f.time)<3:
        return None
    if producer in {MAX,MEAN} and not (
            f.attrs.get("physical_variable")=="air_temperature" and f.attrs.get("units")=="K"
            and f.attrs.get("spatial_semantics")=="grid_estimate" and f.attrs.get("temporal_semantics")=="instantaneous"):
        return None
    ids={key} if producer!=MAX else set()
    for i,node in records.items():
        if (producer!=MEAN and node["operation"]=="bridge.station_series" and node["parents"]==[key]
                and node["parameters"].get("series_kind")=="hourly"
                and (producer!=MAX or not set(node["parameters"])-{"series_kind","_ape_resources"})):
            ids.add(i)
    keys=[n["operation"] for n in records.values() if len(n["parents"])==1 and n["parents"][0] in ids and
          n["operation"] in ALLOWED[producer] and (producer not in {MAX,MEAN} or not n["parameters"])]
    return keys[0] if len(keys)==1 else None


def original(context,producer):
    if context.parameters.get(KEY) not in ALLOWED[producer]:
        return None
    bundle,=context.sources
    d=bundle.dataset;f=d[context.variable]
    kind="air_temperature" if producer!=NONNEG else PARTICULATE
    if (bundle.history or _held(d,f) or not _identity(d) or d.attrs.get("crs")!="EPSG:4326"
            or d.attrs.get("source_role") not in ORIGINS
            or f.attrs.get("source_role",d.attrs.get("source_role")) not in ORIGINS
            or f.dims!=("time","lat","lon") or set(f.coords)!=set(f.dims) or f.size>LIMIT
            or min(f.sizes[k] for k in ("lat","lon"))<2 or f.dtype.kind!="f"
            or _utc_declared(d,f) is False or f.attrs.get("temporal_semantics")!="instantaneous"
            or f.attrs.get("physical_variable")!=kind or not f.attrs.get("physical_definition")
            or any(k in d or d.time.attrs.get("bounds") or d.time.encoding.get("bounds") for k in ("time_bounds","time_bnds"))
            or any(meta.get(x) for meta in (d.attrs,f.attrs) for x in ("recovery_mask","fusion_method","algorithm_id",
                     "calibration_signature","bias_adjustment_applied",*LABELS.values()))):
        raise ValueError("Native hourly raster workflow needs original untreated physical model values on real UTC hours, not measured or detached fields")
    t=_regular_times(d,f,np.timedelta64(1,"h"))
    if not np.array_equal(t,t.astype("datetime64[h]")) or len(t)<3 or np.isinf(f).any():
        raise ValueError("Native hourly raster workflow needs consecutive exact UTC hourly instants and genuine missing values")
    if producer==NONNEG:
        from ecodata.engines.units import UnitEngine

        if (context.model_constraints.get("nonnegative") is not True or f.attrs.get("spatial_semantics")!="cell_mean"
                or not UnitEngine().equivalent(f.attrs.get("units"),"ug m-3")
                or any(v is not None and not np.array_equal(d[k],v) for k,v in
                       (("lat",context.target_lat),("lon",context.target_lon)))):
            raise ValueError("Nonnegative hourly projection needs native modeled PM2.5 on its actual original cell footprint with approved physical zero")
        names={context.variable}
        for k in ("lat","lon"):
            b=d[k].attrs.get("bounds") or d[k].encoding.get("bounds")
            if b not in d:
                raise ValueError("Nonnegative hourly PM2.5 is not a grid without its real native CF cell bounds")
            grid_edges(d,k)
            names.add(b)
        if names!=set(d.data_vars) or f.attrs.get("ancillary_variables") or f.attrs.get("uncertainty_variable"):
            raise ValueError("Scoped hourly PM2.5 projection cannot label unknown ancillary data or uncertainty as post-projection")
    else:
        if f.attrs.get("units")!="K" or f.attrs.get("spatial_semantics")!="grid_estimate":
            raise ValueError("Native hourly centre statistics require original Kelvin centre estimates, not areal measurements")
        if producer==IDW and f.sizes["lat"]*f.sizes["lon"]>64:
            raise ValueError("Native hourly IDW supports only a checked small fixed source geometry")
        if any(not np.isfinite(f[k]).all() or not np.all(np.diff(f[k])>0) for k in ("lat","lon")):
            raise ValueError("Native hourly raster model requires original increasing finite WGS84 axes")
    return d


def location(context,ds,axes):
    target=context.parameters.get("verified_station_target")
    if not isinstance(target,dict) or target.get("crs")!="EPSG:4326" or not target.get("entity_id") or not target.get("source_id"):
        raise ValueError("Hourly center model needs independently located actual station and same-location history")
    if target["source_id"].strip().casefold()==_identity(ds):
        raise ValueError("Hourly center model and its independent measured station may not share a source identity")
    checks=[]
    for k in ("lat","lon"):
        axis=np.asarray(axes[k])
        ix=np.flatnonzero(np.isclose(axis,target[k],rtol=0,atol=1e-8))
        if len(ix)!=1:
            raise ValueError("Hourly station must use an actual declared output model centre; do not guess a nearby station")
        checks.append(float(axis[ix[0]]))
    return dict(entity_id=target["entity_id"],lat=checks[0],lon=checks[1],crs="EPSG:4326",
                source_id=target["source_id"])


def idw_plan(context):
    source=original(context,IDW)
    if source is None:return None
    geo=context.parameters.get("target_grid")
    if (not isinstance(geo,xr.Dataset) or not _identity(geo) or _identity(geo)==_identity(source)
            or geo.attrs.get("crs")!="EPSG:4326" or set(geo.coords)!={"lat","lon"} or geo.data_vars
            or _held(geo,source[context.variable])):
        raise ValueError("Hourly IDW needs a separately identified fixed geometry-only target")
    for k,q in (("lat",context.target_lat),("lon",context.target_lon)):
        a,b=source[k].values,geo[k].values
        if (geo[k].dims!=(k,) or not 2<=len(b)<=8 or not np.array_equal(b,q)
                or not np.isfinite(b).all() or not np.all(np.diff(b)>0) or b[0]<a[0] or b[-1]>a[-1]):
            raise ValueError("Hourly IDW target must be actual unique in-hull rectilinear centres")
    if all(np.array_equal(geo[k],source[k]) for k in ("lat","lon")):
        raise ValueError("Hourly IDW cannot repeat an already identical centre geometry")
    loc=location(context,source,geo) if context.parameters[KEY]==HOUR_MEDIAN else None
    if context.parameters[KEY]==FFILL and context.parameters.get("verified_station_target") is not None:
        raise ValueError("Scoped hourly IDW forward fill works on actual fixed centres and cannot adopt a station role")
    a=source[context.variable].values
    finite=np.isfinite(a).reshape(len(source.time),-1)
    have=finite.all(axis=1)
    if np.any(finite.any(axis=1)!=have) or have.sum()<2 or np.any(a[np.isfinite(a)]<=0):
        raise ValueError("Hourly IDW requires complete Kelvin planes or actual whole-hour outages, never invented donor points")
    return source,geo,loc,have


def idw_result(context,plan,spec,started):
    from pyproj import CRS,Transformer
    from scipy.spatial.distance import cdist
    from .open_source_spatial import finish
    from ecodata.fusion.point_weights import inverse_distance_weights
    from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

    original,geo,loc,have=plan
    lon,lat=np.meshgrid(geo.lon.values,geo.lat.values)
    src_lon,src_lat=np.meshgrid(original.lon.values,original.lat.values)
    # Identical geographic metric and weights as the registered 2-D IDW,
    # batched over true independent plane hours on one fixed geometry.
    metric=CRS.from_proj4(f"+proj=aeqd +lat_0={float(lat.mean())} +lon_0={float(lon.mean())} +datum=WGS84 +units=m")
    tr=Transformer.from_crs("EPSG:4326",metric,always_xy=True)
    x,y=tr.transform(lon.ravel(),lat.ravel(),errcheck=True)
    u,w=tr.transform(src_lon.ravel(),src_lat.ravel(),errcheck=True)
    distance=cdist(np.column_stack([x,y]),np.column_stack([u,w]))
    weights=inverse_distance_weights(distance,2.)
    var=context.variable;inp=original[var];a=np.full((len(have),*lon.shape),np.nan)
    a[have]=((weights@inp.values[have].reshape(int(have.sum()),-1).T)/weights.sum(axis=1)[:,None]).T.reshape((-1,*lon.shape))
    attrs=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate",
               spatial_semantics="grid_estimate",areal_support_status=UNVERIFIED_CENTRE_SUPPORT,**{NATIVE_IDW:True})
    out=xr.Dataset({var:(("time","lat","lon"),a,{**inp.attrs,**attrs})},
        coords=dict(time=original.time,lat=geo.lat,lon=geo.lon),attrs={**original.attrs,**attrs})
    return finish(context,spec,out,{NATIVE_IDW:True,"modeled_not_measured":True,"station_site":loc,
                                  "whole_original_gap_hours":int((~have).sum()),
                                  "native_fixed_centres_forward_scope":context.parameters[KEY]==FFILL,
                                  "no_inferred_or_repeated_hour":True},started)


def projection_result(context,source,spec,started):
    from .open_source_spatial import finish

    f=source[context.variable]
    out=source.assign({context.variable:f.clip(min=0,keep_attrs=True)})
    attrs=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate",**{NATIVE_PROJECTION:True})
    out.attrs.update(attrs); out[context.variable].attrs.update(attrs)
    target=context.parameters.get("verified_station_target")
    p=dict(negative_projection_count=int((f<0).sum()),original_unfilled_cells=int(f.isnull().sum()),
           reference_used=False,**{NATIVE_PROJECTION:True})
    if context.parameters[KEY]==KNN:
        p["station_site"]=location(context,source,source)
    elif target is not None:
        raise ValueError("Native cell forward fill is not a station projection")
    return finish(context,spec,out,p,started)


def median_output(context,out,report):
    source=original(context,MEDIAN)
    if source is None:return out
    v=context.variable;f=source[v];g=out[v]
    geo=context.parameters.get("target_grid")
    if (not isinstance(geo,xr.Dataset) or not _identity(geo) or _identity(geo)==_identity(source)
            or geo.attrs.get("crs")!="EPSG:4326" or _held(geo,f)
            or not np.array_equal(f.time,g.time) or g.dims!=f.dims
            or any(not np.array_equal(g[k],geo[k]) or g[k].min()<f[k].min() or g[k].max()>f[k].max()
                   for k in ("lat","lon"))):
        raise ValueError("Timed center median must retain actual original hours and distinct approved target centres")
    loc=location(context,source,g)
    # Native complete source centre planes or bona fide whole-hour outages.
    mask=np.isfinite(f.values).reshape(len(f.time),-1)
    valid=mask.all(axis=1)
    destination=np.isfinite(g.values).reshape(len(g.time),-1)
    if (np.any(mask.any(axis=1)!=valid) or valid.sum()<2
            or np.any(destination.any(axis=1)!=valid) or np.any(destination.all(axis=1)!=valid)):
        raise ValueError("Timed center median may not invent a value on an actual whole-hour outage")
    physical=dict(spatial_semantics="grid_estimate",source_role="model_estimate",
        ecodata_resource_provenance="model_estimate",spatial_statistic="sample_median",
        areal_support_status="unverified_centre_estimate",**{NATIVE_MEDIAN:True})
    out.attrs.update(physical);out[v].attrs.update(physical)
    report.update(physical,destination_area_statistic_verified=False,station_site=loc)
    return out


def finish_statistic(context,out,report,method):
    """Actual nested sample reductions; an output centre is never a measurement."""
    if method=="median":
        return median_output(context,out,report)
    algorithm={"max":MAX,"mean":MEAN}[method]
    source=original(context,algorithm)
    if source is None:
        return out
    from .station_spatial_prior_support import _spacing
    v=context.variable;f=source[v];g=out[v]
    geo=context.parameters.get("target_grid")
    if (not isinstance(geo,xr.Dataset) or not _identity(geo) or _identity(geo)==_identity(source)
            or geo.attrs.get("crs")!="EPSG:4326" or _held(geo,f) or set(geo.coords)!={"lat","lon"} or geo.data_vars
            or not np.array_equal(f.time,g.time) or g.dims!=f.dims):
        raise ValueError("Native hourly centre statistic needs independent pure spatial geometry and exact original UTC hours")
    windows=[]
    for axis in ("lat","lon"):
        old,step=_spacing(source,axis); new,width=_spacing(geo,axis)
        n,m=map(len,(old,new)); k,r=divmod(n,m)
        if (m<2 or k<2 or r or not np.array_equal(g[axis],geo[axis])
                or not np.isclose(k*step,width,atol=1e-8,rtol=0)
                or not np.allclose(old.reshape(m,k).mean(axis=1),new,atol=1e-8,rtol=0)):
            raise ValueError("Native hourly centre statistic needs distinct original sample blocks and complete matching nested target centres")
        windows.extend((m,k))
    actual=f.values
    finite=np.isfinite(actual).reshape(len(f.time),-1)
    present=finite.all(axis=1)
    if (np.any(finite.any(axis=1)!=present) or present.sum()<2 or np.any(actual[np.isfinite(actual)]<=0)):
        raise ValueError("Native hourly centre statistic must retain real whole-hour gaps, not omit individual cells or create temperature samples")
    reduce={"max":np.max,"mean":np.mean}[method]
    expected=reduce(actual.reshape(len(f.time),*windows),axis=(2,4))
    if not np.allclose(g.values,expected,atol=1e-8,rtol=0,equal_nan=True):
        raise ValueError("Live hourly statistic changed the original modeled samples or manufactured a value during an outage")
    loc=location(context,source,g) if algorithm==MAX else None
    physical=dict(spatial_semantics="grid_estimate",source_role="model_estimate",spatial_statistic="sample_"+method,
                  ecodata_resource_provenance="model_estimate",areal_support_status="unverified_centre_estimate",
                  **{LABELS[algorithm]:True})
    out.attrs.update(physical);g.attrs.update(physical)
    report.update(physical,destination_area_statistic_verified=False,original_missing_model_hours=int((~present).sum()))
    if loc is not None:
        report["station_site"]=loc
    return out


def check_station_bridge(source,variable,target):
    latest=source.history[-1] if source.history else None
    if latest is None or latest.method not in LABELS:
        if any(source.dataset.attrs.get(k) for k in LABELS.values()):
            raise ValueError("Reloaded derived raster cannot forge the live native hourly station bridge")
        return
    if latest.parameters.get(LABELS[latest.method]):
        site=latest.parameters.get("station_site")
        if not isinstance(site,dict) or not isinstance(target,dict):
            raise ValueError("Native hourly raster needs a live verified surveyed station match")
        _same_station(site,target)
        if (site["source_id"]!=target.get("source_id")
                or any(not np.any(np.isclose(source.dataset[k].values,site[k],atol=1e-8,rtol=0)) for k in ("lat","lon"))):
            raise ValueError("Native hourly raster cannot substitute a new station or unsupported target point")
