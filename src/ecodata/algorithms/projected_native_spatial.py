"""Narrow whole-graph handoff for declared particulate centers and nested cell areas."""
from dataclasses import replace

import numpy as np
import xarray as xr

from .native_nearest_edk import _identity,_protected
from .projected_timed_area_mean import _check_model_time_roles
from .raster_reconstruction_task import _utc_declared,grid_edges
from ecodata.spatial.regridding import uses_unverified_centre_support

RASTER="raster_task.nonnegative"
SERIES="constraint.series_nonnegative"
AREA="spatial.conservative"
PAIRS={(RASTER,AREA),(SERIES,"spatial.regrid.nearest"),(SERIES,"spatial.xarray_min")}
KEY="_scoped_native_particulate_area_projection"
B_ROOT="_scoped_native_particulate_area_origin"
MODEL_ROLES={"model","simulation","forecast","model_estimate"}


def compatible_model_origin(dataset,field):
    return (
        dataset.attrs.get("source_role") in MODEL_ROLES
        and field.attrs.get("source_role",dataset.attrs.get("source_role")) in MODEL_ROLES
        and all(a.get("ecodata_resource_provenance") in {None,*MODEL_ROLES}
                for a in (dataset.attrs,field.attrs))
    )


def public_pair(graph):
    nodes=graph.get("nodes",())
    if len(nodes)!=2:
        return None
    a,b=nodes
    if ((a.get("algorithm"),b.get("algorithm")) in PAIRS and graph.get("output")==b.get("id")
            and b.get("parents")==[a.get("id")] and len(a.get("parents",()))==1
            and a["parents"][0].startswith("source:")
            and not a.get("parameters") and not b.get("parameters")):
        return a,b


def _model(context,*,area):
    d=context.sources[0].dataset
    v=context.variable
    f=d.get(v)
    dims=("lat","lon") if area else ("time","lat","lon")
    if (f is None or f.dims!=dims or d.attrs.get("crs")!="EPSG:4326"
            or not _identity(d) or _protected(d.attrs,f.attrs)
            or not compatible_model_origin(d,f)
            or any(attrs.get(k) for attrs in (d.attrs,f.attrs) for k in
                   ("calibration_signature","fusion_method","distribution_transform","recovery_mask"))
            or f.attrs.get("physical_variable") not in {
                "particulate_matter_2p5","mass_concentration_of_pm2p5_ambient_aerosol_in_air"}
            or f.attrs.get("units") not in {"ug/m3","ug m-3","µg/m³"}
            or f.attrs.get("temporal_semantics")!="interval_mean"):
        raise ValueError("Native particulate projection needs an unprotected original modeled grid with physical units; not station or measured values")
    _check_model_time_roles(d, f)
    time=f.coords.get("time")
    bound=(time.attrs.get("bounds") or time.encoding.get("bounds")) if time is not None else None
    raw=d.get(bound)
    if (time is None or time.dtype.kind!="M" or np.isnat(time.values).any()
            or not _utc_declared(d,f) or raw is None or raw.dtype.kind!="M"
            or np.isnat(raw.values).any() or (time.ndim==0)!=area):
        raise ValueError("Native particulate projection requires genuine bounded UTC application intervals")
    if area:
        if (raw.shape!=(2,) or raw.values[0]!=time.values or raw.values[1]-raw.values[0]!=np.timedelta64(1,"h")):
            raise ValueError("Native particulate area clipping requires one exact UTC hourly mean and real bounds")
    elif (raw.dims[:1]!=("time",) or raw.shape!=(len(time),2)
           or not np.array_equal(raw.values[:,0],time.values)
           or not np.all(raw.values[:,1]>raw.values[:,0]) or not np.all(np.diff(time.values)>np.timedelta64(0,"s"))):
        raise ValueError("Native particulate clipping requires real start-labelled UTC intervals")
    if not np.isfinite(f.values).all():
        raise ValueError("Native particulate projection requires finite model values before applying its documented zero floor")
    return d


def projection_authority(context,graph):
    """Ordinary scanner can authorize only these declared modeled PM fields."""
    matched=public_pair(graph)
    if not matched or context.model_constraints.get("nonnegative") is not None or len(context.sources)!=1:
        return context
    a,_=matched
    try:
        _model(context,area=a["algorithm"]==RASTER)
    except (ValueError,TypeError,KeyError):
        return context
    return replace(context,model_constraints={**context.model_constraints,"nonnegative":True})


def _geometry(raw,target,v):
    if (not isinstance(target,xr.Dataset) or set(target.coords)!={"lat","lon"}
            or target.attrs.get("crs")!="EPSG:4326" or not _identity(target)
            or _identity(target)==_identity(raw) or _protected(target.attrs,*[d.attrs for d in target.variables.values()])
            or raw[v].attrs.get("spatial_semantics")!="cell_mean"
            or raw.attrs.get("spatial_semantics","cell_mean")!="cell_mean" or uses_unverified_centre_support(raw,v)):
        raise ValueError("Conservative projection needs genuine original cell_mean support and a distinct unprotected areal footprint")
    names=[target[axis].attrs.get("bounds") or target[axis].encoding.get("bounds") for axis in ("lat","lon")]
    if not all(names) or set(target.data_vars)!=set(names) or any(n not in target for n in names):
        raise ValueError("Conservative projection needs two explicit target area bounds without numerical predictor values")
    edges=[]
    for axis in ("lat","lon"):
        if not (raw[axis].attrs.get("bounds") or raw[axis].encoding.get("bounds")):
            raise ValueError("Conservative projection cannot infer missing original cell area bounds")
        before,after=grid_edges(raw,axis),grid_edges(target,axis)
        if (len(raw[axis])!=2*len(target[axis]) or not np.allclose(after,before[::2],rtol=0,atol=1e-10)
                or not np.allclose(np.diff(before),np.diff(before)[0],rtol=0,atol=1e-10)
                or not np.allclose(raw[axis].values,(before[:-1]+before[1:])/2,rtol=0,atol=1e-10)
                or not np.allclose(target[axis].values,(after[:-1]+after[1:])/2,rtol=0,atol=1e-10)):
            raise ValueError("Conservative projection requires complete disjoint native 2x2 area footprints with no inferred bounds")
        edges.append(before)
    return edges,names


def clip_context(context):
    raw=_model(context,area=True)
    v=context.variable
    _geometry(raw,context.parameters.get("target_grid"),v)
    if context.model_constraints.get("nonnegative") is not True:
        raise ValueError("Native area clipping needs the authorized physical nonnegative floor")
    # A is a pure value constraint; only B receives the coarse target.
    return replace(context,target_lat=tuple(raw.lat.values),target_lon=tuple(raw.lon.values))


def area_recipe(context,raw,parent):
    produced=context.sources[0].dataset;v=context.variable
    target=context.parameters.get("target_grid")
    edges,names=_geometry(raw,target,v)
    if (parent.get("algorithm")!=RASTER or parent.get("report",{}).get("negative_projection_count")
             !=int((raw[v]<0).sum())
            or any(not np.array_equal(raw[k],produced[k]) for k in ("lat","lon","time","time_bounds"))
            or any(not np.array_equal(grid_edges(raw,k),grid_edges(produced,k)) for k in ("lat","lon"))
            or not np.array_equal(np.maximum(raw[v].values,0),produced[v].values)
            or not np.array_equal(context.target_lat,target.lat.values) or not np.array_equal(context.target_lon,target.lon.values)):
        raise ValueError("Conservative projection requires the live actually clipped values on the original bounded cells")
    return target,edges,names


def attest_result(context,result,plan):
    target,edges,names=plan
    z=context.sources[0].dataset
    v=context.variable
    pred=result.data.dataset
    lat,lon=edges
    areas=np.diff(np.sin(np.deg2rad(lat)))[:,None]*np.diff(np.deg2rad(lon))[None,:]
    shape=(len(target.lat),2,len(target.lon),2)
    expected=(areas*z[v].values).reshape(shape).sum((1,3))/areas.reshape(shape).sum((1,3))
    if (not np.allclose(pred[v],expected,rtol=0,atol=1e-9)
            or any(not np.array_equal(pred[a],target[a]) for a in ("lat","lon"))
            or not np.array_equal(pred.time,z.time) or not np.array_equal(pred.time_bounds,z.time_bounds)):
        raise ValueError("Conservative numerical output disagrees with the actual clipped original areas and UTC support")
    out=pred.assign({name:target[name].variable for name in names})
    for axis,name in zip(("lat","lon"),names):
        out[axis].attrs={**out[axis].attrs,"bounds":name}
    return replace(result,data=replace(result.data,dataset=out),report={**result.report,
        "verified_actual_native_nonnegative_conservative":True,"original_UTC_and_true_target_bounds_preserved":True})
