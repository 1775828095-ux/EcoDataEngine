"""Boundary between a live original rain-area Detail and one surveyed gauge."""
from dataclasses import replace

import numpy as np
import xarray as xr
from scipy import sparse

from ecodata.core.schemas import EcoDataBundle
from ecodata.spatial.regridding import uses_unverified_centre_support
from .native_nearest_edk import _identity, _protected
from .prior_graph_replay import _training_only, _window
from .raster_reconstruction_task import grid_edges, overlap_weights
from .spatiotemporal_detail import Reconstruction
from .station_grid_fusion import _daily, declared_utc_day, check_daily_station_parent
from .station_series import _same_station, _station_location

A="fusion.spatiotemporal_detail"
B="fusion.station_grid_ratio"
KEY="_live_native_detail_gauge_ratio_replay"
EXTRA=("detail_historical_peer","detail_historical_visible","detail_historical_coarse")
ARCHIVES=("historical_simulation",*EXTRA,"training_reference")
MODEL={"simulation","forecast","model_estimate","model"}
MEASURED={"measured","observation","observations","measurement"}


def compilation(records,context):
    if not set(EXTRA)&(context.parameters.get("prior_resources") or {}).keys():
        return {}
    computed={k:r for k,r in records.items() if r["operation"]!="source"}
    if not any(r["operation"]==B and r["parents"] and records[r["parents"][0]]["operation"]==A
               for r in computed.values()):
        return {}
    if len(computed)!=2 or context.validation_reference is not None or any(k in context.parameters for k in
            ("_station_grid_workflow","_workflow_calendar_window","target_grid","fitted_state")):
        raise ValueError("Native Detail-gauge ratio scope needs an exact two-node registered application, not a validation or desktop acceptance route")
    ka,a=next(((k,r) for k,r in computed.items() if r["operation"]==A),(None,{}))
    kb,b=next(((k,r) for k,r in computed.items() if r["operation"]==B),(None,{}))
    raw,_point=a.get("parents",()),b.get("parents",())
    if (not ka or not kb or len(raw)!=2 or len(_point)!=2 or _point[0]!=ka
            or len(set((*raw,_point[1])))!=3 or not all(records[i]["operation"]=="source" for i in (*raw,_point[1]))
            or type(a["parameters"].get("fine_index")) is not int or a["parameters"]["fine_index"]!=0
            or type(a["parameters"].get("detail_strength")) not in (int,float)
            or not 0<=a["parameters"]["detail_strength"]<=1 or b["parameters"].get("sampling")!="bilinear"):
        raise ValueError("Native Detail-gauge ratio requires two real original grid parents and a distinct original surveyed gauge")
    idx=tuple(int(records[i]["parameters"]["source"][6:]) for i in (*raw,_point[1]))
    return {ka:True,kb:dict(roots=idx, alpha=a["parameters"]["detail_strength"])}


def _scores(ds,v):
    if any(_protected(m.attrs) or str(m.attrs.get("protected","")).strip().casefold() in {"true","1"}
           for m in (ds,*ds.variables.values())):
        raise ValueError("Locked scoring cannot supply native Detail or the gauged ratio fit")
    allowed={"train","training","development","application"}
    for key in ("split","partition","data_split","dataset_split"):
        if key in ds and (ds[key].size>1_000_000 or not np.isin(
                np.char.lower(np.char.strip(ds[key].values.astype(str))),sorted(allowed)).all()):
            raise ValueError("Protected or undeclared rows cannot supply native Detail or the gauged ratio fit")
    if ds[v].attrs.get("recovery_mask") or any(ds.attrs.get(k) for k in ("fusion_method","bias_adjustment_applied","calibration_signature")):
        raise ValueError("Native Detail replay cannot use an earlier adjusted/detached product as an original field")


def _area(ds,v):
    _scores(ds,v)
    f=ds[v]
    if (f.size>2_000_000 or f.attrs.get("spatial_semantics")!="cell_mean" or uses_unverified_centre_support(ds,v)
            or f.attrs.get("units")!="mm/day" or f.attrs.get("physical_variable")!="precipitation_amount"
            or f.attrs.get("temporal_semantics")!="accumulation" or not f.attrs.get("physical_definition")
            or not _identity(ds) or not np.isfinite(f).all()):
        raise ValueError("Native Detail requires finite original true areal daily rain, never point estimates")
    _daily(ds,v);declared_utc_day(ds,v)
    windows=ds.time_bounds.values
    if (not np.array_equal(windows[:,0],ds.time.values) or not np.array_equal(windows[:,0],windows[:,0].astype("datetime64[D]"))
            or any(str(a["timezone"]).strip().casefold() not in {"utc","etc/utc","z","+00:00"}
                   for a in (ds.attrs,f.attrs,ds.time.attrs) if a.get("timezone"))):
        raise ValueError("Native Detail rain requires actual UTC day-start labels and complete CF daily bounds")
    result=[]
    for ax in ("lat","lon"):
        axis=ds[ax]
        name=axis.attrs.get("bounds") or axis.encoding.get("bounds")
        if (not name or name not in ds or not np.all(np.diff(axis.values)>0)):
            raise ValueError("Native Detail rain requires true fixed original cell edges")
        result.append(grid_edges(ds,ax))
    return windows,result


def _recipe(original,peer,visible,coarse,v,actual=None):
    native=[_area(ds,v) for ds in (original,peer,visible,coarse)]
    if (any(ds.attrs.get("source_role") not in MODEL for ds in (original,peer))
            or any(ds.attrs.get("source_role") not in MEASURED for ds in (visible,coarse))
            or len({_identity(original),_identity(peer),_identity(visible)})!=3
            or _identity(peer)!=_identity(coarse)
            or not all(np.array_equal(native[0][0],other[0]) for other in native[1:])
            or any(ds[v].attrs.get("physical_definition")!=original[v].attrs.get("physical_definition")
                   for ds in (peer,visible,coarse))
            or any(not original[ax].equals(ds[ax]) for ds in (peer,visible) for ax in ("lat","lon"))
            or any(not np.array_equal(edge,earlier) for branch in (native[1][1],native[2][1])
                   for edge,earlier in zip(native[0][1],branch))):
        raise ValueError("Native Detail grid/visible/measured branches must keep exact original physical footprints, separate identities and common UTC")
    request=dict(variable=v,target_lat=list(original.lat.values),target_lon=list(original.lon.values),
                 target_times=list(map(str,original.time.values)))
    reconstruction=actual or Reconstruction(visible,coarse,request)
    if (reconstruction.variable!=v or any(not np.array_equal(reconstruction.request["target_"+ax],original[ax].values)
                                          for ax in ("lat","lon"))
            or not reconstruction.coarse_values.time.equals(original.time)):
        raise ValueError("The live original Detail recipe cannot be replaced by the verified station target")
    y,x=native[0][1]; cy,cx=native[3][1]
    h=sparse.kron(overlap_weights(y,cy,latitude=True),overlap_weights(x,cx),format="csr")
    if h.shape!=reconstruction.operator.shape or np.max(abs((h-reconstruction.operator).data),initial=0.)>1.e-10:
        raise ValueError("Live native Detail requires exact actual area correspondence")
    aggregate=lambda src: (h@src[v].values.reshape(len(src.time),-1).T).T
    if not np.allclose(aggregate(peer),coarse[v].values.reshape(len(coarse.time),-1),rtol=0,atol=1.e-9):
        raise ValueError("The original coarse observed daily anchor must match the physically encoded model parent")
    return reconstruction,aggregate


def native_target(context):
    original,peer=(s.dataset for s in context.sources)
    recipe=context.parameters.get("reconstruction")
    if not isinstance(recipe,Reconstruction):
        raise ValueError("Native Detail-gauge ratio needs original fine and coarse observations")
    _recipe(original,peer,recipe.fine,recipe.coarse,context.variable,actual=recipe)
    return replace(context,target_lat=tuple(original.lat.values),target_lon=tuple(original.lon.values))


def bind(context,outer,spec,detail_plugin):
    resources=context.parameters.get("prior_resources") or {}
    if set(resources)!=set(ARCHIVES) or not all(isinstance(d,xr.Dataset) for d in resources.values()):
        raise ValueError("Native Detail ratio needs all five distinctly bound earlier reference roles")
    target=context.parameters.get("verified_station_target")
    if not target:
        raise ValueError("Native Detail ratio needs the independently approved real gauge location")
    v=context.variable
    f0,p0,g0=(outer.sources[i].dataset for i in spec["roots"])
    current,gauge=(s.dataset for s in context.sources)
    receipt=context.sources[0].history[-1] if context.sources[0].history else None
    if (not receipt or receipt.method!=A or receipt.parameters.get("reference_used") is not False
            or receipt.parameters.get("detail_strength")!=spec["alpha"]
            or _identity(current)!=_identity(f0) or any(not current[k].equals(f0[k]) for k in ("lat","lon","time"))):
        raise ValueError("Ratio must consume the actual live native Detail, not a preprocessed substitute")
    recipe=outer.parameters["reconstruction"]
    old_f,old_p,old_v,old_c,early_g=(resources[k] for k in ARCHIVES)
    cutoff=_area(f0,v)[0][0,0]
    for role,ds,origin in zip(ARCHIVES,(old_f,old_p,old_v,old_c,early_g),(f0,p0,recipe.fine,recipe.coarse,g0)):
        _training_only(ds,v,role)
        _scores(ds,v)
        _window(ds,v,cutoff)
        if (ds.attrs.get("ecodata_resource_for")!=origin.attrs.get("source_id")
                or ds.attrs.get("ecodata_resource_variable")!=v or _identity(ds)!=_identity(origin)):
            raise ValueError("Earlier material must explicitly match its own original native application source")
    now_site=check_daily_station_parent(gauge,v)
    prior_site=check_daily_station_parent(early_g,v,prior=True)
    _scores(now_site,v);_scores(prior_site,v)
    place=_station_location(now_site,v,measured=True)
    _same_station(place,target);_same_station(place,_station_location(prior_site,v,measured=True))
    if target.get("source_id")!=place["source_id"]:
        raise ValueError("Approved native Detail gauge must identify the same original surveyed instrument")
    _,live_aggregate=_recipe(f0,p0,recipe.fine,recipe.coarse,v,actual=recipe)
    if (not np.array_equal(current.time_bounds,f0.time_bounds)
            or not np.allclose(live_aggregate(current),recipe.coarse[v].values.reshape(len(recipe.coarse.time),-1),rtol=0,atol=1.e-9)):
        raise ValueError("Actual live Detail must retain original UTC support and the verified observed coarse area")
    if (_identity(now_site) in {_identity(f0),_identity(p0),_identity(recipe.fine),_identity(recipe.coarse)}
            or not np.array_equal(context.target_lat,(place["lat"],))
            or not np.array_equal(context.target_lon,(place["lon"],))
            or not np.array_equal(now_site.time_bounds,f0.time_bounds)
            or not np.array_equal(prior_site.time_bounds,old_f.time_bounds)
            or not bool(now_site[v].isnull().any())):
        raise ValueError("Native Detail ratio application requires a physically distinct same-window gauge with genuine missing values")
    for new,old in zip((f0,p0,recipe.fine,recipe.coarse),(old_f,old_p,old_v,old_c)):
        now,then=_area(new,v),_area(old,v)
        if (then[0][-1,1]>=now[0][0,0] or not all(new[k].equals(old[k]) for k in ("lat","lon"))
                or any(not np.array_equal(x,y) for x,y in zip(now[1],then[1]))):
            raise ValueError("Earlier Detail archive must be strictly earlier and preserve each original native geometry")
    earlier,aggregate=_recipe(old_f,old_p,old_v,old_c,v)
    earlier_ctx=replace(context,sources=(EcoDataBundle(old_f),EcoDataBundle(old_p)),
      target_lat=tuple(old_f.lat.values),target_lon=tuple(old_f.lon.values),
      parameters=dict(reconstruction=earlier,fine_index=0,detail_strength=spec["alpha"]),validation_reference=None)
    old=detail_plugin.run(earlier_ctx).data.dataset
    if (not np.array_equal(old.time_bounds,prior_site.time_bounds)
            or not np.allclose(aggregate(old),old_c[v].values.reshape(len(old_c.time),-1),rtol=0,atol=1.e-9)):
        raise ValueError("Actual earlier Detail replay must reproduce the trusted coarse support and exact gauge windows")
    old=old.assign_attrs(training_end=str(old.time.values[-1]),split="train")
    check=dict(actual_earlier_detail_replay=True,original_native_two_source_geometry=True,
               distinct_point_measured=place["entity_id"],training_utc_days=int(len(old.time)),
               application_targets_used_for_fitting=False)
    return replace(context,parameters=dict(context.parameters,
        prior_resources=dict(historical_simulation=old,training_reference=prior_site),_checked_station_grid_replay=check))
