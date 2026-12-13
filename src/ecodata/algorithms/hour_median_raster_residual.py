"""Apply the same hour-of-day median to native cells on a sealed earlier model history."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import TransformRecord
from .contracts import AlgorithmResult
from .live_station_residual_surface import surface
from .live_temporal_geometry import _held
from .native_nearest_edk import _identity, _protected
from .raster_reconstruction_task import grid_edges
from .workflow_station_ports import checked_observation_parent

A="baseline.temporal_hour_median"
B="fusion.residual"
ORDINARY="raster_task.station.pykrige_ordinary"
RESOURCE="hour_median_original_model_history"
STAGE="_executor_actual_grid_hour_medians"
ROLE={"simulation","forecast"}
REPORT="fitted_actual_earlier_native_cell_UTC_hour_medians"


def stage(records,node,ctx):
    if not isinstance(ctx.parameters.get(RESOURCE),xr.Dataset):
        return None
    for key,row in records.items():
        if (row["operation"],len(row["parents"])) not in {(B,2),(ORDINARY,1)}:
            continue
        up=records[row["parents"][0]]
        if (up["operation"]!=A or len(up["parents"])!=1
                or (row["operation"]==B and records[row["parents"][1]]["operation"]!="source")):
            continue
        root=records[up["parents"][0]]
        if root["operation"]!="source":
            continue
        ind=int(root["parameters"]["source"][6:])
        if node==row["parents"][0]:return ("produce",ind)
        if node==key:return ("consume" if row["operation"]==B else "consume_ordinary",ind)
    return None


def _grid(d,v,*,history):
    f=d.get(v);clock=f.coords.get("time") if f is not None else None
    from .raster_reconstruction_task import _utc_declared

    if (f is None or f.dims!=("time","lat","lon") or set(f.coords)!=set(f.dims)
            or clock is None or clock.dtype.kind!="M" or np.isnat(clock.values).any()
            or not _utc_declared(d,f) or not np.all(np.diff(clock)==np.timedelta64(1,"h"))
            or not (168<=len(clock)<=744 if history else 3<=len(clock)<=24)
            or f.dtype.kind!="f" or f.size>750000 or d.attrs.get("crs")!="EPSG:4326"
            or not _identity(d) or d.attrs.get("source_role") not in ROLE
            or f.attrs.get("source_role",d.attrs["source_role"]) not in ROLE or _held(d,f)
            or any(k in d for k in ("time_bounds","time_bnds")) or clock.attrs.get("bounds") or clock.encoding.get("bounds")
            or f.attrs.get("spatial_semantics")!="cell_mean" or f.attrs.get("temporal_semantics")!="instantaneous"
            or f.attrs.get("physical_variable")!="air_temperature" or f.attrs.get("units")!="K"
            or not f.attrs.get("physical_definition") or f.attrs.get("recovery_mask")
            or np.isinf(f).any() or history and not np.isfinite(f).all()):
        raise SchemaError("Grid hour medians require bounded original native instantaneous Kelvin model cubes with actual hourly UTC and no protected values")
    for ax in ("lat","lon"):
        if (f[ax].dims!=(ax,) or not 3<=f[ax].size<=32 or not np.isfinite(f[ax]).all()
                or not (np.diff(f[ax])>0).all()
                or (f[ax].attrs.get("bounds") or f[ax].encoding.get("bounds")) not in d):
            raise SchemaError("Grid hour medians need the exact independently declared real original native cell footprint")
        grid_edges(d,ax)
    return f


def plan(ctx):
    source,=ctx.sources;d=source.dataset;v=ctx.variable
    h=ctx.parameters[RESOURCE]
    f=_grid(d,v,history=False);old=_grid(h,v,history=True)
    if (source.history or ctx.parameters.get("allow_training") is not True
            or ctx.validation_reference is not None or ctx.auxiliaries
            or ctx.parameters.get("require_uncertainty") or ctx.model_constraints.get("require_uncertainty")
            or h.attrs.get("split") not in {"train","training","development"}
            or h.attrs.get("ecodata_resource_for")!=d.attrs["source_id"]
            or _identity(d)==_identity(h)
            or not d.attrs.get("model_configuration_id") or h.attrs.get("model_configuration_id")!=d.attrs["model_configuration_id"]
            or old.attrs["physical_definition"]!=f.attrs["physical_definition"]
            or old.time.values[-1]>=f.time.values[0]
            or any(not np.array_equal(old[k],f[k]) or not np.array_equal(grid_edges(h,k),grid_edges(d,k)) for k in ("lat","lon"))):
        raise SchemaError("Grid hour medians need a separate original, matched earlier development model archive, not a single measured station or held data")
    gaps=np.isnan(f.values)
    if not gaps.any() or gaps.sum()>256 or np.any(gaps.all(axis=0)):
        raise SchemaError("Grid hour medians need an actual bounded missing cell, not a complete source or grid reconstruction")
    earlier_hours=pd.DatetimeIndex(old.time.values).hour
    use_hours=pd.DatetimeIndex(f.time.values).hour
    if any(np.sum(earlier_hours==hour)<7 for hour in np.unique(use_hours)):
        raise SchemaError("Grid hour median requires at least seven real earlier archived hours per needed cell/clock group")
    means={hour:np.median(old.values[earlier_hours==hour],axis=0) for hour in np.unique(use_hours)}
    actual=np.where(gaps,np.stack([means[h] for h in use_hours]),f.values)
    return f,old,gaps,actual


def run(ctx,checked):
    f,old,gaps,actual=checked
    src=ctx.sources[0];ds=src.dataset.copy(deep=False)
    name=ctx.variable+"__earlier_hour_median"
    ds[ctx.variable]=f.copy(data=actual)
    ds[name]=(f.dims,gaps.astype("uint8"))
    role=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
    ds.attrs.update(role);ds[ctx.variable].attrs.update(role,recovery_mask=name)
    r={REPORT:True,"method":"hour_median","actual_earlier_model_hours":len(old.time),
       "actual_filled_native_cells":int(gaps.sum()),"retained_original_cells_unchanged":True,
       "temporal_extrapolation":False,"prior_measured_observations_created":False,"locked_labels_used":False}
    return AlgorithmResult(replace(src,dataset=ds,history=(TransformRecord(A,r,int(f.size),int(f.size)),)),A,r)


def consume(ctx,original,meta):
    src,peer=ctx.sources;d,r=src.dataset,peer.dataset
    v=ctx.variable
    f=surface(d,d[v],cube=True);o=surface(original.dataset,original.dataset[v],cube=True)
    event=src.history[-1] if src.history else None
    report=meta.get("report") or {}
    mask=d.get(f.attrs.get("recovery_mask"))
    if (peer.history or original.history or not event or event.method!=A or meta.get("algorithm")!=A
            or event.parameters!=report or report.get(REPORT) is not True or not _identity(r)
            or _identity(r) in {_identity(d),_identity(ctx.parameters[RESOURCE])}
            or _identity(d)!=_identity(original.dataset) or not np.isfinite(f).all() or mask is None
            or any(not np.array_equal(f[k],o[k]) for k in ("time","lat","lon"))
            or mask.dims!=f.dims or not np.array_equal(mask.values,np.isnan(o.values))
            or np.sum(mask.values)!=report.get("actual_filled_native_cells")
            or not np.array_equal(f.values[~mask.values.astype(bool)],o.values[~mask.values.astype(bool)])
            or "value" not in r or not 3<=r.value.size<=512 or _protected(r.attrs,r.value.attrs)
            or r.attrs.get("physical_definition")!=f.attrs["physical_definition"]
            or {"z","height","pressure"}&set(r.variables)):
        raise SchemaError("Grid hour median residual needs actual restored native model values and a distinct original independent measured cohort")
    measured=checked_observation_parent(r,field_metadata={})
    clock=np.unique(measured.time.values)
    if (measured.value.size!=r.value.size or not np.isin(clock,f.time.values).all()
            or not len(clock)==1 or not bool(mask.sel(time=clock[0]).any())):
        raise SchemaError("Grid hour median residual needs the same genuine UTC measured hour as an actually restored cell")
    d=d.sel(time=clock[0]).rename({mask.name:"original_model_background_cell_recovered_by_earlier_hour_median"})
    d["original_model_background_cell_recovered_by_earlier_hour_median"].attrs.update(
        long_name="Actual native model cell restored before residual; not a measured value or residual uncertainty")
    d[v].attrs.pop("recovery_mask",None)
    from .live_hourly_residual_grid import AUDIT

    return replace(ctx,sources=(replace(src,dataset=d),replace(peer,dataset=measured)),
                   parameters={**ctx.parameters,AUDIT:{"actual_hourly_residual_background_producer":A,
                         "actual_A_changed_cells_at_B_epochs":int(mask.sel(time=clock[0]).sum()),
                         "independent_B_measurement":True}})


def consume_ordinary(ctx,original,meta):
    """Actual native hour-median model plane, at one explicitly approved recovered hour."""
    from .raster_reconstruction_task import _utc_declared
    from .native_nearest_edk import _PROTECTED

    src,=ctx.sources;d=src.dataset;v=ctx.variable;before=original.dataset
    f=surface(d,d[v],cube=True);o=surface(before,before[v],cube=True)
    proof=meta.get("report") or {}
    recent=src.history[-1] if src.history else None
    g=ctx.parameters.get("target_grid");archive=ctx.parameters.get(RESOURCE)
    if (not isinstance(archive,xr.Dataset) or not recent or recent.method!=A or meta.get("algorithm")!=A or recent.parameters!=proof or proof.get(REPORT) is not True
            or _identity(d)!=_identity(before) or ctx.observations is not None or ctx.auxiliaries or ctx.validation_reference is not None
            or not isinstance(g,xr.Dataset) or g.data_vars or set(g.coords)!={"lat","lon","time"}
            or not _identity(g) or _identity(g) in {_identity(d),_identity(archive)}
            or g.attrs.get("source_role")!="target_geometry" or g.attrs.get("crs")!="EPSG:4326"
            or _protected(g.attrs,*(g[k].attrs for k in g.coords))
            or str(g.attrs.get("dataset_split","")).strip().casefold() in _PROTECTED
            or str(g.attrs.get("protected","")).strip().casefold() in {"1","true","yes"}):
        raise SchemaError("Raster Ordinary hour median needs actual live native modeled recovery and independent approved geometry, not a single station")
    if (g.time.ndim or g.time.dtype.kind!="M" or not _utc_declared(g,g.time) or g.time.values not in o.time.values
            or g.time.attrs.get("bounds") or g.time.encoding.get("bounds")
            or not all(np.array_equal(f[k],o[k]) for k in ("time","lat","lon"))):
        raise SchemaError("Raster Ordinary hour median geometry must select one genuine original UTC")
    epoch=g.time.values
    _,_,gaps,expected=plan(replace(ctx,sources=(original,)))
    mask=d.get(f.attrs.get("recovery_mask"))
    if (mask is None or mask.dims!=f.dims or not np.array_equal(mask,gaps)
            or not np.array_equal(f.values,expected) or not bool(mask.sel(time=epoch).any())
            or f.lat.size*f.lon.size*g.lat.size*g.lon.size>65_536):
        raise SchemaError("Raster Ordinary needs actual hour median numeric donors at an hour with real recovered model cells")
    for k in ("lat","lon"):
        q=g[k].values
        if (g[k].dims!=(k,) or q.dtype.kind not in "fiu" or not 2<=q.size<=20 or not np.isfinite(q).all()
                or not (np.diff(q)>0).all() or not f[k].values[0]<q[0]<=q[-1]<f[k].values[-1]):
            raise SchemaError("Raster Ordinary target must have genuinely distinct centre locations inside model support")
    plane=d.sel(time=epoch).drop_vars(mask.name);plane[v].attrs.pop("recovery_mask",None)
    return replace(ctx,sources=(replace(src,dataset=plane),),target_lat=tuple(g.lat.values),target_lon=tuple(g.lon.values)),(
                    A,str(plane.time.values),int(mask.sel(time=epoch).sum()))


def ordinary_receipt(ctx,result,proof):
    from .raster_ordinary_live_centres import after

    result=after(ctx,result,proof[:2])
    r={**result.report,"parent_numeric_values_used":True,"actual_earlier_hour_median_cells_at_B_UTC":proof[2],
       "new_station_measurements_created":False}
    result.data.dataset.attrs.update(actual_earlier_hour_median_cells_at_B_UTC=proof[2])
    return replace(result,report=r)
