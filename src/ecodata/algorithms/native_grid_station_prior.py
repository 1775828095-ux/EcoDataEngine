"""Exact area/statistic output as one located model predictor, never a measurement."""
from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from . import legacy_daily_conservative_station as area
from . import station_grid_areal_quantile as roles
from .station_grid_fusion import check_daily_station_parent,canonical_daily_bounds,declared_utc_day,_daily
from .station_grid_workflow import _checked_modeled_samples,_checked_centre_target,_MODEL_PROVENANCE

LEGACY="spatial.conservative"
MODERN="spatial.regrid.conservative"
MIN="spatial.xarray_min"
RATIO="bias.prior_series_ratio"
AFFINE="bias.prior_series_affine"
MEAN="spatial.xarray_mean"
BILINEAR="spatial.bilinear"
CENTRE_PRODUCERS={MEAN,BILINEAR}
PAIRS={(LEGACY,RATIO),(MODERN,RATIO),(LEGACY,AFFINE),(MIN,AFFINE),(MEAN,RATIO),(BILINEAR,RATIO)}
AREA_PRODUCERS={LEGACY,MODERN}
ROUTE="_actual_grid_statistic_station_prior"
STAGE="_c12_native_grid_station_prior_stage"
RECEIPT="verified_native_grid_statistic_station_covariate"


def public(graph):
    if len(graph["nodes"])!=2:
        return None
    a,b=graph["nodes"]
    if ((a["algorithm"],b["algorithm"]) in PAIRS and not a["parameters"]
            and b["parameters"] in ({},{"replay_training_prefix":True}) and b["id"]==graph["output"]
            and len(a["parents"])==1 and a["parents"][0].startswith("source:") and b["parents"]==[a["id"]]):
        return a["algorithm"],b["algorithm"]
    return None


def compile_exact(records,key):
    b=records[key]
    if len(b["parents"])!=1:
        return None
    akey=b["parents"][0]
    a=records[akey]
    if ((a["operation"],b["operation"]) not in PAIRS or len(a["parents"])!=1 or a["parameters"]):
        return None
    parent=a["parents"][0]
    if records[parent]["operation"]!="source":
        return None
    if b["parameters"].get("replay_training_prefix") is False:
        raise ValueError("Grid station prior cannot skip actual same-prefix replay for an opaque retained fit")
    if b["parameters"] not in ({},{"replay_training_prefix":True}):
        return None
    name=records[parent]["parameters"]["source"]
    if not name.startswith("source") or not name[6:].isdigit():
        return None
    return dict(a=akey,source=parent,index=int(name[6:]),operation=a["operation"],calibration=b["operation"])


def _geo(context,op):
    t=context.parameters.get("target_grid")
    if (not isinstance(t,xr.Dataset) or set(t.coords)!={"lat","lon"} or "time" in t.dims
            or t.attrs.get("crs")!="EPSG:4326"):
        raise ValueError("Grid-station prior requires a linked geometry-only WGS84 target with true CF cell bounds")
    fields=set() if op==BILINEAR else {area._bounds(t,k)[0] for k in ("lat","lon")}
    if op==BILINEAR:
        for axis,limit in (("lat",90),("lon",180)):
            k=t[axis]
            if (k.dims!=(axis,) or k.size<2 or not np.isfinite(k).all()
                    or np.any(abs(k.values)>limit) or np.any(np.diff(k)<=0.)
                    or k.attrs.get("bounds") or k.encoding.get("bounds")):
                raise ValueError("Bilinear prior needs only actual increasing geographic target centres, not area metadata")
    if set(t.data_vars)!=fields or roles._protected(t.attrs,*(z.attrs for z in t.variables.values())):
        raise ValueError("Station grid target must provide only independent confirmed area bounds, never held values")
    return t


def _native_centres(ds,v,op):
    roles.reject_role(ds,v)
    f=ds[v]
    r={str(a[k]).strip().casefold() for a in (ds.attrs,f.attrs)
        for k in ("source_role","ecodata_resource_provenance") if a.get(k)}
    if (not roles._identity(ds) or not r or not r<=_MODEL_PROVENANCE or ds.attrs.get("crs")!="EPSG:4326"
            or f.dims!=("time","lat","lon") or any(f.sizes[ax]<3 for ax in ("lat","lon"))
            or any(tuple(f.coords[k].dims)!=(k,) for k in f.dims)
            or tuple(f.attrs.get(k) for k in roles._META[:2])!=("mm/day","precipitation_amount")
            or not f.attrs.get("physical_definition")
            or tuple(f.attrs.get(k) for k in roles._META[3:])!=("accumulation","grid_estimate")
            or any(a.get(k) for a in (ds.attrs,f.attrs) for k in ("physical_area_source","areal_support_status",
                   "spatial_statistic","algorithm_id","bias_adjustment_applied","calibration_signature",
                   "fusion_method","recovery_mask","distribution_transform"))):
        raise ValueError("Need original native modeled daily rain centre estimates, never measured labels or area averages")
    for k,limit in (("lat",90),("lon",180)):
        x=ds[k]
        if not np.isfinite(x).all() or np.any(abs(x.values)>limit) or np.any(np.diff(x)<=0.):
            raise ValueError("Model centre axes must be actual finite ordered WGS84 locations")
        if op==MEAN:
            area._bounds(ds,k)  # Actual bins describe membership, never a physical area estimator.
        elif x.attrs.get("bounds") or x.encoding.get("bounds"):
            raise ValueError("Bilinear prior needs native model centres without an area description")
    d=canonical_daily_bounds(ds)
    _daily(d,v);declared_utc_day(d,v)
    if (not np.array_equal(d.time_bounds.values[:,0],d.time_bounds.values[:,0].astype("datetime64[D]"))
            or not np.isfinite(f).all() or bool((f<0).any())):
        raise ValueError("Require complete nonnegative true UTC daily model-centre rainfall")
    return d


def stage(context,identifier):
    target=_geo(context,identifier)
    raw=context.sources[0].dataset
    roles.reject_role(raw,context.variable)
    if identifier in CENTRE_PRODUCERS:
        d=_native_centres(raw,context.variable,identifier)
        if identifier==MEAN:
            n, sy, sx=(d.sizes[k] for k in ("time","lat","lon"))
            ty, tx=(target.sizes[k] for k in ("lat","lon"))
            if min(ty,tx)<2 or 2*ty>sy or 2*tx>sx or n*ty*tx>250_000:
                raise ValueError("Native sample-mean target exceeds the real nested-cell or bounded output budget")
        if identifier==BILINEAR:
            for k in ("lat","lon"):
                if (target[k].size>128 or float(target[k].min())<=float(d[k].min())
                        or float(target[k].max())>=float(d[k].max())):
                    raise ValueError("Bilinear station target must be strictly inside bounded native centre geometry")
            n=d.sizes["time"]; sy,sx=d.sizes["lat"],d.sizes["lon"]
            ty,tx=target.sizes["lat"],target.sizes["lon"]
            if n*max(ty*tx,sy*tx,ty*sx)>250_000:
                raise ValueError("Bilinear model centre target/mixed-axis budget exceeded")
        return context
    if identifier==MIN:
        roles._prepared(raw,context.variable,None,raw.attrs.get("source_id"))
        return context
    return replace(context,parameters={**context.parameters,area.KEY:area.TOKEN})


def _point(raw,actual,geo,gauge,v,op):
    z=actual[v]
    matches=(actual.attrs.get("spatial_regridding_method")=="bilinear" if op==BILINEAR else actual.attrs.get("algorithm_id")==op)
    if (not matches or actual.attrs.get("source_id")!=raw.attrs.get("source_id")
            or z.dims!=("time","lat","lon") or not np.array_equal(raw.time,actual.time)
            or tuple(z.attrs.get(k) for k in roles._META[:-1])!=tuple(raw[v].attrs.get(k) for k in roles._META[:-1])):
        raise ValueError("The station predictor must be the actual requested A, with the native clock and matching rain units")
    if op==MEAN:
        _checked_modeled_samples(raw,actual,geo,v,center_mean=True,gauge=gauge)
    elif op==BILINEAR:
        _checked_centre_target(raw,actual,geo)
        if (z.attrs.get("spatial_semantics")!="grid_estimate" or z.attrs.get("spatial_statistic")
                or any(k.attrs.get("bounds") or k.encoding.get("bounds") for k in (actual.lat,actual.lon))):
            raise ValueError("A live bilinear grid must remain model centre estimates only")
        reference=raw[v].interp(lat=geo.lat,lon=geo.lon,method="linear")
        if not np.allclose(reference.values,z.values,atol=1.e-10,rtol=1.e-10):
            raise ValueError("Bilinear actual model output disagrees with its native-centre stencil")
    elif op==MIN:
        _checked_modeled_samples(raw,actual,geo,v,extremum="min",gauge=gauge)
    elif (z.attrs.get("spatial_semantics")!="cell_mean"
            or z.attrs.get("areal_support_status")!="exact_spherical_overlap_of_modeled_cell_means"
            or any(not np.array_equal(actual[k],geo[k]) or not np.array_equal(
                    area._bounds(actual,k)[1],area._bounds(geo,k)[1]) for k in ("lat","lon"))):
        raise ValueError("Station predictor needs the live bounded conservative model-area product")
    if "time_bounds" in actual and not np.array_equal(raw.time_bounds,actual.time_bounds):
        raise ValueError("Grid-produced values disagree with the actual original UTC day boundaries")
    target={}
    for k in ("lat","lon"):
        x=float(gauge[k].item())
        if op==BILINEAR:
            i=np.flatnonzero(np.isclose(geo[k],x,rtol=0,atol=1.e-9))
            if len(i)!=1:
                raise ValueError("The true gauge must be at a unique actual bilinear target centre")
            target[k]=int(i[0]);continue
        _,b=area._bounds(geo,k)
        inside=np.flatnonzero((b[:,0]+1.e-9<x)&(x<b[:,1]-1.e-9))
        d=abs(geo[k].values-x)
        if len(inside)!=1 or not np.array_equal(inside,np.flatnonzero(np.isclose(d,d.min(),rtol=0,atol=1.e-9))):
            raise ValueError("Surveyed gauge is not unambiguously inside its actual model cell")
        target[k]=int(inside[0])
    values=z.isel(target).values
    if not np.isfinite(values).all() or (values<0).any():
        raise ValueError("Only finite nonnegative live predictors can calibrate actual rain")
    attrs={**raw[v].attrs,"spatial_semantics":"point_estimate","source_role":"model_estimate",
           "ecodata_resource_provenance":"model_estimate","support_mapping":"one grid covariate for a surveyed instrument, not measurement"}
    for k in ("spatial_statistic","ecodata_resource_role","ecodata_resource_for","ecodata_resource_variable"):
        attrs.pop(k,None)
    d=xr.Dataset({v:(("time","lat","lon"),values[:,None,None],attrs),"time_bounds":raw.time_bounds},
      coords={"time":raw.time,"lat":gauge.lat,"lon":gauge.lon},
      attrs=dict(source_id=raw.attrs["source_id"],source_role="model_estimate",ecodata_resource_provenance="model_estimate",
                 crs="EPSG:4326",time_basis="UTC",station_id=gauge.attrs["station_id"],
                 entity_id=gauge.attrs["station_id"],grid_predictor_producer=op))
    return d,target


def bind(context,executor,plan):
    from .autonomous_decision import Executor
    from .prior_graph_replay import validate_replay_binding,_fit_series_state,_VERIFIED_STATION_GRID_SERIES_REPLAY
    from .station_series import station_target_from_dataset

    p=context.parameters; v=context.variable
    if p.get("fitted_state") is not None or p.get("observation_state_update"):
        raise ValueError("Grid-station prior forbids a pre-fitted replacement or contemporary refit")
    prior=p.get("prior_resources",{})
    old=prior.get("historical_simulation"); gauge=prior.get("training_reference")
    if not all(isinstance(ds,xr.Dataset) for ds in (old,gauge)):
        raise ValueError("Grid-station prior needs separate earlier native original grid and independent measured gauge")
    raw=executor.context.sources[plan["index"]].dataset; raw_id=raw.attrs.get("source_id")
    for ds in (raw,old,gauge):
        roles.reject_role(ds,v)
    op=plan["operation"]
    if op in CENTRE_PRODUCERS:
        raw=_native_centres(raw,v,op);old=_native_centres(old,v,op)
    else:
        raw=roles._prepared(raw,v,None,raw_id);old=roles._prepared(old,v,None,raw_id)
    cap=pd.Timestamp(raw.time_bounds.values[0,0])
    if p.get("prior_replay_application_start") is not None:
        cap=min(cap,pd.Timestamp(p["prior_replay_application_start"]))
    for key,ds in (("historical_simulation",old),("training_reference",gauge)):
        if (ds.attrs.get("ecodata_resource_role")!=key or ds.attrs.get("ecodata_resource_for")!=raw_id
                or ds.attrs.get("ecodata_resource_variable")!=v):
            raise ValueError("Earlier role, original model identity and physical rain channel must be explicitly matched")
        validate_replay_binding(key,ds,raw,v,cap)
    gauge=check_daily_station_parent(gauge,v,prior=True)
    site=station_target_from_dataset(gauge,v)
    if (roles._identity(gauge)==roles._identity(raw) or not roles._identity(gauge)
            or gauge[v].attrs.get("physical_definition")!=raw[v].attrs.get("physical_definition")
            or any(not np.array_equal(old[k],gauge[k]) for k in ("time","time_bounds")) or len(old.time)<30):
        raise ValueError("Need independent calibrated-support gauge, exact earlier paired UTC days and matching physical rain")
    if site["crs"]!="EPSG:4326" or any(
        not np.array_equal(raw[k],old[k]) or (op!=BILINEAR and not np.array_equal(
           area._bounds(raw,k)[1],area._bounds(old,k)[1])) for k in ("lat","lon")):
        raise ValueError("The original grid and separate earlier grid must share the real native centres and, where declared, bin bounds")
    geo=_geo(context,op);live=context.sources[0]
    last=live.history[-1] if live.history else None
    trusted=(last and (last.method==op or (op==BILINEAR and last.method=="spatial.regrid.bilinear"
                                            and last.parameters.get("method")=="bilinear")))
    if not trusted:
        raise ValueError("Grid-station prior needs the real in-process A producer, not a detached substitute")
    current,target=_point(raw,live.dataset,geo,gauge,v,op)
    local=replace(executor.context,sources=(EcoDataBundle(old),),observations=None,auxiliaries=(),
                  validation_reference=None,validation_role=None,input_quality=None,
                  parameters={"target_grid":geo},target_lat=tuple(geo.lat.values),target_lon=tuple(geo.lon.values))
    local=stage(local,op)
    replay=Executor(local,executor.registry,account=executor.account,phase=executor.phase,defer_resource_preparation=True)
    previous,trace=replay.execute({"raw":{"operation":"source","parents":[],"parameters":{"source":"source0"}},
                                   "area":{"operation":op,"parents":["raw"],"parameters":{}}},"area")
    executor.calls+=replay.calls
    earlier,lookup=_point(old,previous,geo,gauge,v,op)
    if target!=lookup or trace[-1]["operation"]!=op:
        raise ValueError("Earlier A did not map the independent gauge onto the same actual target model cell")
    lineage=sha256(json.dumps((op,target,list(geo.lat.values),list(geo.lon.values)),sort_keys=True).encode()).hexdigest()
    fit=_fit_series_state(plan["calibration"],earlier,gauge,current,v,pd.DatetimeIndex(earlier.time.values),lineage,
                          confirmed_station_point_pair=True)
    checks=dict(status="REFITTED_ON_REPLAYED_HISTORY",operations=[op],prefix_sha256=lineage,
       training_records=len(earlier.time),used_application_values_for_fitting=False,used_acceptance_labels_for_fitting=False,
       **{RECEIPT:dict(modeled_covariate_not_measurement=True,original_measured_station=gauge.attrs["source_id"],
                       gauge_cell_indices=target,reused_same_earlier_native_operation=True,explicit_original_support=True,
                       model_input_support=("center_sample_mean" if op==MEAN else "bilinear_center_estimate"
                                            if op==BILINEAR else "declared_area_model"),no_observation_manufactured=True)})
    return replace(context,sources=(EcoDataBundle(current,live.history),),
       parameters={**p,"fitted_state":fit,"_verified_station_grid_series_replay":_VERIFIED_STATION_GRID_SERIES_REPLAY,
                   "resource_preparation":{**p.get("resource_preparation",{}),"prior_graph_replay":checks}})
