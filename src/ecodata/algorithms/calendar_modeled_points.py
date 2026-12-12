"""Daily climatology at a verified modeled location after actual original point gridding."""
from dataclasses import replace

import numpy as np
import xarray as xr

from ecodata.core.exceptions import EcoDataError,SchemaError
from .native_nearest_edk import _identity
from .native_modeled_fallback import _declared_model

PGRID="bridge.points_to_grid"
SERIES="bridge.station_series"
RKEY="verified_native_modeled_daily_point_grid"
RASTER="verified_native_day_centre_remap_for_site_calendar"
REVIEWED_REMAPS={
    "raster_task.spatial.bilinear","raster_task.fusion.idw","raster_task.station.metpy_linear",
}
LEGACY_NEAREST="spatial.nearest"
NEAREST_KERNEL="spatial.regrid.nearest"
TEMPORAL="temporal.raster_nearest"


def attest_native_interval_selection(context,out):
    """Retain only actual archived native day support; missing days stay missing."""
    bundle,=context.sources
    ds=bundle.dataset;v=context.variable
    f=ds[v];o=out[v]
    target=context.parameters.get("verified_station_target")
    if (bundle.history or not isinstance(target,dict) or not target.get("source_id")
            or not _identity(ds) or target["source_id"]==ds.attrs.get("source_id")
            or ds.attrs.get("crs")!="EPSG:4326" or not _declared_model(ds,f)
            or f.dims!=("time","lat","lon") or o.dims!=f.dims
            or not f.attrs.get("physical_definition") or f.attrs.get("spatial_semantics")!="grid_estimate"
            or any(f.attrs.get(k) or ds.attrs.get(k) for k in ("recovery_mask","fusion_method","bias_adjustment_applied"))
            or not 3<=o.sizes["time"]<f.sizes["time"] or o.size>32768
            or not all(f[k].equals(o[k]) for k in ("lat","lon"))):
        return None
    from .station_series import _regular_times,_daily_units,_nearest

    try:
        ticks=_regular_times(out,o,np.timedelta64(1,"D"))
        label,edges,_,_=_daily_units(out,o,o.attrs["units"],ticks)
        if (not np.array_equal(edges.values[:,0],ticks)
                or not np.array_equal(ticks,ticks.astype("datetime64[D]"))
                or not np.array_equal(ds[label].sel(time=ticks).values,edges.values)
                or not np.array_equal(f.sel(time=ticks).values,o.values,equal_nan=True)):
            return None
        _nearest(o,out,target,("lat","lon"))
    except (ValueError,TypeError,KeyError,IndexError,SchemaError):
        return None
    vals=o.values
    seen=np.isfinite(vals).sum(axis=(1,2))
    if (not np.all((seen==0)|(seen==o.sizes["lat"]*o.sizes["lon"]))
            or int(np.count_nonzero(seen==0))!=1 or not seen[0] or not seen[-1]
            or np.isinf(vals).any() or (vals[np.isfinite(vals)]<0).any()):
        return None
    return dict(source_id=_identity(ds),site_source_id=target["source_id"],producer=TEMPORAL,
        true_native_days=len(ticks),native_gap_days=1,created_measurements=False)


def attest_daily_raster(context, out, method, plan=None):
    """Only actual bounded same-clock model-centre remapping, no latest/held frame."""
    if (method not in REVIEWED_REMAPS | {LEGACY_NEAREST} or len(context.sources)!=1
            or context.sources[0].history):
        return None
    from .raster_nearest_daily_station import daily_station_nearest_plan

    native=context.sources[0].dataset;v=context.variable
    raw=native[v]
    target=context.parameters.get("verified_station_target")
    if (not isinstance(target,dict) or not target.get("source_id")
            or raw.dims!=("time","lat","lon") or raw.size>32768 or not _declared_model(native,raw)
            or not raw.attrs.get("physical_definition") or not _identity(native)
            or raw.attrs.get("spatial_semantics") not in {"grid_estimate","cell_mean"}
            or native.attrs.get("crs")!="EPSG:4326"):
        return None
    try:
        if plan is None:plan=daily_station_nearest_plan(context)
        if plan is None:return None
        bounds, axes, observed=plan
        tick=raw.time.values
        arr=out[v]
        if (arr.dims!=("time","lat","lon") or arr.size>65536 or len(tick)<3
                or int(np.count_nonzero(~observed))!=1
                or not np.array_equal(tick,tick.astype("datetime64[D]"))
                or not np.array_equal(native[bounds].values[:,0],tick)
                or not np.array_equal(out[bounds],native[bounds]) or not np.array_equal(arr.time,tick)
                or not all(np.array_equal(arr[k],axis) for k,axis in zip(("lat","lon"),axes))
                or not np.isfinite(arr.values[observed]).all() or (arr.values[observed]<0).any()
                or not np.isnan(arr.values[~observed]).all()):
            return None
        if method==LEGACY_NEAREST:
            expected=raw.interp(lat=arr.lat,lon=arr.lon,method="nearest")
            if not np.allclose(expected.values,arr.values,rtol=0,atol=1e-12,equal_nan=True):
                return None
    except (SchemaError,KeyError,TypeError,ValueError,IndexError):
        return None
    return dict(source_id=_identity(native),site_source_id=target["source_id"],producer=method,
        true_native_days=len(tick),native_gap_days=1,created_measurements=False)


def attest_point_grid(context,source,field,out,method):
    # Merely replaying archive data, a labeled raster or a station table
    # cannot issue this proof. Only the executed exact linear transformation.
    if (method!="linear" or field.dims!=("time","point") or len(context.sources)!=2
            or context.sources[0].history or context.sources[1].history):
        return None
    from .station_series import _daily_units, _regular_times
    from scipy.spatial import Delaunay, QhullError

    target=context.sources[1].dataset
    f=out[context.variable]
    sid,tid=_identity(source),_identity(target)
    if (source.attrs.get("crs")!="EPSG:4326" or target.attrs.get("crs")!="EPSG:4326"
            or not sid or not tid or sid==tid or target.data_vars or set(target.coords)!={"lat","lon"}
            or not _declared_model(source,field) or field.attrs.get("spatial_semantics")!="point_estimate"
            or any(field.attrs.get(k) or source.attrs.get(k) for k in
                   ("point_sampling_original_areal_support","recovery_mask","fusion_method","bias_adjustment_applied"))
            or field.attrs.get("units")!="mm/day" or field.attrs.get("temporal_semantics")!="accumulation"
            or not field.attrs.get("physical_definition")
            or not 4<=field.sizes["point"]<=128 or field.size>65536 or f.size>65536
            or min(f.sizes["lat"],f.sizes["lon"])<2
            or not all(f[k].equals(target[k]) and field[k].dims==("point",) for k in ("lat","lon"))):
        return None
    from .station_series import _not_protected

    try:
        _not_protected(source,field);_not_protected(target,target)
        clock=_regular_times(source,field,np.timedelta64(1,"D"))
        _,bounds,_,_=_daily_units(source,field,field.attrs["units"],clock)
        if (not np.array_equal(bounds.values[:,0],clock)
                or not np.array_equal(clock,clock.astype("datetime64[D]"))
                or not np.array_equal(f.time,clock) or not np.array_equal(out[bounds.name],bounds)):
            return None
        points=np.column_stack((field.lon.values,field.lat.values))
        query=np.column_stack([z.ravel() for z in np.meshgrid(f.lon.values,f.lat.values)])
        if (len(np.unique(points,axis=0))!=len(points) or not np.isfinite(points).all()
                or np.abs(points[:,0]).max()>180 or np.abs(points[:,1]).max()>85
                or (Delaunay(points).find_simplex(query)<0).any()):
            return None
    except (ValueError,IndexError,KeyError,SchemaError,QhullError):
        return None
    vals=field.values
    if np.isinf(vals).any() or (vals[np.isfinite(vals)]<0).any():
        return None
    finite=np.isfinite(vals).sum(axis=1)
    missing=finite==0
    made=np.isfinite(f.values).sum(axis=(1,2))
    if (not missing.any() or missing.all() or not np.all((finite==0)|(finite==len(points)))
            or not np.array_equal(made,np.where(missing,0,f.sizes["lat"]*f.sizes["lon"]))):
        return None
    return dict(source_id=sid,target_geometry_id=tid,true_native_days=len(clock),
        native_gap_days=int(missing.sum()),original_modeled_points=len(points),created_measurements=False)


def actual_modeled_site(context):
    source,=context.sources
    if len(source.history)!=2:
        return None
    before,after=source.history
    if before.method==PGRID:
        proof=before.parameters.get(RKEY)
    elif before.method in REVIEWED_REMAPS | {NEAREST_KERNEL,TEMPORAL}:
        proof=before.parameters.get(RASTER)
        if (not proof or proof.get("producer")!=(LEGACY_NEAREST if before.method==NEAREST_KERNEL else before.method)):
            return None
    else:
        return None
    if not proof or after.method!=SERIES:
        return None
    from .station_series import verified_station_estimate,_station_location,_same_station

    v=context.variable; ds=source.dataset
    site=context.parameters.get("verified_station_target")
    f=ds[v]
    shapes=f.dims==("time","lat","lon") and f.shape[1:]==(1,1)
    if (not site or not shapes or not _declared_model(ds,f)
            or proof.get("source_id")!=_identity(ds)
            or site.get("source_id")!=after.parameters.get("station_location_source_id")
            or (before.method!=PGRID and site.get("source_id")!=proof.get("site_source_id"))
            or site.get("source_id") in (None,proof.get("source_id"),proof.get("target_geometry_id"))
            or after.parameters.get("time_bounds_verified") is not True or after.parameters.get("created_measurements") is not False
            or not verified_station_estimate(source,v,"daily_precipitation")
            or f.sizes["time"]!=proof.get("true_native_days") or f.isnull().sum().item()!=proof.get("native_gap_days")):
        return None
    _same_station(_station_location(ds,v),site)
    return proof


def bind(context, *, phase):
    """Derive, do not reuse, coefficients from identified earlier original observations."""
    if len(context.sources)!=1 or not (scope:=actual_modeled_site(context)):
        return context
    from .daily_calendar_recovery_prior import verified_prior_receipt
    from .resource_preparation import _prior_series
    from .paired_station_search import fitted_prior
    import pandas as pd

    ds=context.sources[0].dataset;v=context.variable
    supplied=context.parameters.get("fitted_state")
    raw=context.parameters.get("prior_resources") or {}
    ref=raw.get("training_reference")
    if (phase not in {"search","development","repair_development"} or context.validation_role is not None
            or context.parameters.get("allow_training") is not True or raw.get("historical_simulation") is not None or
            not isinstance(ref,xr.Dataset)):
        raise SchemaError("Modeled point calendar needs explicitly allowed independent earlier measured daily calendar")
    # Check the separate original measured values and comparable point
    # geometry, not equal provenance. No role or spatial attrs are rewritten.
    obs=_prior_series(ref,ds,v,matched_modeled_point=True)
    site=context.parameters["verified_station_target"]
    training=pd.DataFrame(dict(grid_time=obs.index,observed=obs.values))
    state=fitted_prior(training,source_id=ds.attrs["source_id"],unit="mm/day",station=site["entity_id"],calibration=False)
    state.attrs.update(retained_entity_id=site["entity_id"],retained_latitude=site["lat"],retained_longitude=site["lon"])
    receipt=verified_prior_receipt(context,state,matched_modeled_point=True)
    if (not receipt or (supplied is not None and not verified_prior_receipt(context,supplied,matched_modeled_point=True))):
        raise SchemaError("Modeled point calendar needs the complete earlier same surveyed station measured year, not an archived or overlapping fit")
    return replace(context,parameters={**context.parameters,"fitted_state":state})
