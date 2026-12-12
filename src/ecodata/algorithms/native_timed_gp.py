"""Bounded sequence of same-epoch independent measured GP fits, not temporal filling."""
from dataclasses import replace
import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle
from .raster_reconstruction_task import _utc_declared
from .open_source_stations import verified_station_epoch


def proven_independent_gp_times(context):
    if len(context.sources)!=1:
        return None
    raw=context.sources[0]
    ds=raw.dataset
    field=ds.get(context.variable)
    if (field is None or field.dims!=("time","lat","lon") or field.sizes["time"]<2
            or raw.history or context.auxiliaries or "gp_pressure_observations" in context.parameters
            or "gp_universal_observations" in context.parameters):
        return None
    times=field.time.values
    if (context.semantic_type!="continuous" or field.size>180_000 or len(times)>24
            or field.time.dtype.kind!="M" or np.isnat(times).any() or not np.all(times[1:]>times[:-1])
            or field.attrs.get("temporal_semantics")!="instantaneous" or not _utc_declared(ds,field)
            or field.time.attrs.get("bounds") or field.time.encoding.get("bounds")
            or ("time_bounds" in ds or "time_bnds" in ds) or not np.isfinite(field).all()):
        raise SchemaError("Native multi-time GP needs complete finite ordered real UTC instants (not averaged intervals)")
    role=str(ds.attrs.get("source_role","")).casefold()
    obs=context.observations
    model_id=ds.attrs.get("source_id")
    measured_id=obs.attrs.get("source_id") if isinstance(obs,pd.DataFrame) else None
    if (not isinstance(obs,pd.DataFrame) or "time" not in obs or "split" not in obs
            or not all(isinstance(value,str) and value.strip().casefold() not in {"","unknown","none","nan"}
                       for value in (model_id,measured_id))
            or model_id.strip().casefold()==measured_id.strip().casefold()
            or role not in {"model_estimate","simulation","forecast"} or obs.attrs.get("source_role")!="measured"
            or obs.attrs.get("temporal_semantics")!="instantaneous"):
        raise SchemaError("Native multi-time GP needs truly independent identified modeled and instantaneous measured inputs")
    protected={"test","validation","holdout","heldout","formal","acceptance","evaluation"}
    labels=("split","partition","data_split","role")
    if (not obs.split.eq("train").all() or any(str(obs.attrs.get(k,"")).strip().casefold() in protected for k in labels)
            or any(obs[k].astype(str).str.strip().str.casefold().isin(protected).any() for k in labels if k in obs)):
        raise SchemaError("Native multi-time GP may not use protected observations; only raw development train rows")
    wanted=pd.DatetimeIndex(times,tz="UTC")
    recorded=pd.to_datetime(obs.time,utc=True,errors="coerce")
    if recorded.isna().any() or set(recorded)!=set(wanted):
        raise SchemaError("Native multi-time GP requires independent observations at every exact UTC epoch")
    from pyproj import CRS
    from pyproj.exceptions import CRSError

    try:
        if (not obs.attrs.get("crs") or not context.parameters.get("observation_crs")
                or not CRS.from_user_input(obs.attrs["crs"]).equals(CRS.from_user_input(context.parameters["observation_crs"]),
                                                               ignore_axis_order=True)):
            raise SchemaError("Native multi-time GP measurement CRS conflicts with the verified data")
    except (TypeError,ValueError,CRSError) as error:
        raise SchemaError("Native multi-time GP needs actual observation CRS") from error
    target=context.parameters.get("target_grid")
    if isinstance(target,xr.Dataset):
        if "time" in target:
            raise SchemaError("Native multi-time GP retains original UTC clocks, not a new target time")
        cells=target.sizes.get("lat",0)*target.sizes.get("lon",0)
    elif context.target_lat is not None and context.target_lon is not None:
        cells=len(context.target_lat)*len(context.target_lon)
    else:
        cells=field.sizes["lat"]*field.sizes["lon"]
    if not cells or cells*len(times)>180_000:
        raise SchemaError("Native multi-time GP exceeds the bounded spatial work budget")
    groups=[]
    for i,date in enumerate(wanted):
        rows=obs.loc[recorded.eq(date)].copy()
        rows.attrs=dict(obs.attrs)
        if (len(rows)<3 or len(rows)>250 or verified_station_epoch(rows,context)!=times[i]
                or "qc_flag" not in rows or not rows.qc_flag.eq("VALID").all()):
            raise SchemaError("Native multi-time GP needs verified native UTC epoch and a finite measured cohort per frame")
        groups.append(replace(context,sources=(EcoDataBundle(ds.isel(time=i,drop=False)),),observations=rows))
    return ds,groups


def run_proven_independent_gp_times(plugin, context, plan, started):
    from .open_source_spatial import finish
    source,groups=plan
    values=[plugin.run(local).data.dataset.drop_vars("time") for local in groups]
    out=xr.concat(values,dim=source.time,coords="minimal",compat="equals",join="exact")
    # Native matching bounds are fixed geometry, not one value per fitted
    # clock. Never reconstruct missing edges or relabel onto a shifted grid.
    from .raster_reconstruction_task import grid_edges

    retained=[]
    for axis in ("lat","lon"):
        name=source[axis].attrs.get("bounds") or source[axis].encoding.get("bounds")
        declared=out[axis].attrs.get("bounds") or out[axis].encoding.get("bounds")
        if not name or name not in source or declared not in {None,name} or not np.array_equal(out[axis],source[axis]):
            continue
        original=source[name]
        try:
            bounds=grid_edges(source,axis)
        except ValueError:
            continue
        if np.any(abs(bounds)>(90 if axis=="lat" else 180)):
            continue
        candidate=out.get(name)
        if candidate is not None:
            if candidate.dims==("time",*original.dims):
                expected=np.broadcast_to(original.values,(len(values),*original.shape))
            elif candidate.dims==original.dims:
                expected=original.values
            else:
                continue
            if not np.array_equal(candidate.values,expected):
                continue
        out[name]=original
        out[axis].attrs["bounds"]=name
        out[axis].encoding.pop("bounds",None)
        retained.append(axis)

    out.time.attrs=dict(source.time.attrs)
    out.time.encoding=dict(source.time.encoding)
    meta=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate",temporal_semantics="instantaneous")
    out.attrs.update(meta)
    out[context.variable].attrs.update(meta)
    out.residual_gp_std.attrs.update(uncertainty_scope="native same-instant conditional GP residual standard deviation; not total temporal error")
    report=dict(verified_native_utc_frames=len(groups),actual_independent_measured_rows=sum(len(g.observations) for g in groups),
                temporally_interpolated_in_A=False,accuracy_assessed=False,retained_fixed_spatial_axes=retained)
    return finish(context,plugin.spec,out,report,started)
