"""Use one genuine native GP lattice before separately specified raster Ordinary centres."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr

from .native_nearest_edk import _identity, _protected, _PROTECTED, _ROLE_LABELS
from .open_source_stations import verified_station_epoch
from .raster_reconstruction_task import _utc_declared

A = "fusion.gp_residual"
B = "raster_task.station.pykrige_ordinary"
KEY = "_native_gp_before_distinct_raster_ordinary"


def scope(context):
    if context.parameters.get(KEY) is not True:
        return context,None
    config=context.parameters
    (bundle,)=context.sources
    src=bundle.dataset
    field=src.get(context.variable)
    target=config.get("target_grid")
    if (not isinstance(target,xr.Dataset) or target.data_vars or target.attrs.get("crs")!="EPSG:4326"
            or set(target.coords) not in ({"lat","lon"},{"lat","lon","time"})
            or _protected(target.attrs) or context.target_lat is None or context.target_lon is None):
        raise ValueError("Native GP to raster Ordinary requires independent WGS84 target geometry only, not scoring or substitute values")
    if all(axis in src.coords and np.array_equal(src[axis],target[axis]) and np.array_equal(src[axis],wanted)
           for axis,wanted in (("lat",context.target_lat),("lon",context.target_lon))):
        # Same support is not an extra numerical algorithm; leave the prior
        # no-new-information/explicit subset behavior unmodified.
        return context,None
    if (field is None or field.dims!=("lat","lon") or set(field.coords)!={"lat","lon","time"}
            or min(field.shape)<3 or field.size>256 or field.time.ndim or field.time.dtype.kind!="M"
            or np.isnat(field.time.values) or src.attrs.get("crs")!="EPSG:4326" or not _utc_declared(src,field)
            or field.attrs.get("temporal_semantics")!="instantaneous" or field.time.attrs.get("bounds")
            or field.time.encoding.get("bounds") or {"time_bounds","time_bnds"}&set(src.variables)
            or field.attrs.get("spatial_semantics") not in {"grid_estimate","point_estimate","cell_mean"}
            or src.attrs.get("source_role") not in {"simulation","forecast","model_estimate"}
            or _protected(src.attrs,field.attrs) or not np.isfinite(field.values).all()
            or not _identity(src) or not all(field.attrs.get(k) for k in ("units","physical_variable"))
            or context.auxiliaries or context.validation_reference is not None):
        raise ValueError("Native GP to raster Ordinary requires a finite identified native modeled raster at one genuine UTC instant; no averages, layers or scoring")
    if _identity(src)==_identity(target):
        raise ValueError("Native GP to raster Ordinary requires an independently declared target, not the model replaced by geometry")
    if "time" in target.coords and (target.time.ndim or target.time.dtype.kind!="M" or not _utc_declared(target,target.time)
                                    or target.time.values!=field.time.values):
        raise ValueError("Native GP to raster Ordinary target UTC differs from the original native UTC instant")
    ob=context.observations
    if (not isinstance(ob,pd.DataFrame) or not 3<=len(ob)<=250 or not _identity(ob) or _identity(ob)==_identity(src)
            or _identity(ob)==_identity(target) or ob.attrs.get("source_role")!="measured"
            or _protected(ob.attrs) or ob.attrs.get("temporal_semantics")!="instantaneous"
            or ob.attrs.get("crs")!="EPSG:4326" or config.get("observation_crs")!="EPSG:4326"
            or not {"station_id","latitude","longitude","time","qc_flag","variable","unit","split","value"}<=set(ob)
            or not ob['split'].eq("train").all() or not ob.qc_flag.eq("VALID").all()
            or ob.station_id.isna().any() or not ob.station_id.astype(str).str.strip().ne('').all()
            or not ob.station_id.is_unique or ob.duplicated(["latitude","longitude"]).any()
            or any(ob[k].astype(str).str.strip().str.casefold().isin(_PROTECTED).any() for k in _ROLE_LABELS if k in ob)
            or ("source_role" in ob and not ob.source_role.eq("measured").all())
            or set(ob.variable)!={field.attrs["physical_variable"]} or set(ob.unit)!={field.attrs["units"]}
            or not np.isfinite(ob[["latitude","longitude","value"]].to_numpy(float)).all()
            or verified_station_epoch(ob,context)!=field.time.values):
        raise ValueError("Native GP to raster Ordinary needs separately identified original finite train stations with matching quantity, unit and exact UTC")
    dest_cells=1
    new=False
    for axis,column,limit,want in (("lat","latitude",90,context.target_lat),("lon","longitude",180,context.target_lon)):
        raw=src[axis].values
        query=np.asarray(want,dtype=float)
        if (raw.dtype.kind not in "fiu" or not np.isfinite(raw).all() or not np.all(np.diff(raw)>0)
                or float(abs(raw).max())>limit or query.ndim!=1 or len(query)<2 or target[axis].dims!=(axis,)
                or not np.array_equal(query,target[axis]) or not np.isfinite(query).all() or not np.all(np.diff(query)>0)
                or query[0]<raw[0] or query[-1]>raw[-1] or not ob[column].between(raw[0],raw[-1]).all()):
            raise ValueError("Native GP to raster Ordinary needs covered real sites and actual target centres inside the finite native geometry")
        dest_cells*=query.size
        new |= not np.isin(query,raw).all()
    if not new or dest_cells>4096:
        raise ValueError("Native GP to raster Ordinary needs bounded, genuinely new query centres, not a repeated subset")
    native=xr.Dataset(coords={d:src[d].reset_coords(drop=True) for d in ("lat","lon")},attrs=dict(crs=src.attrs["crs"]))
    return replace(context,target_lat=tuple(src.lat.values),target_lon=tuple(src.lon.values),
        parameters={**config,"target_grid":native}),dict(native_gp_kept_original_centres=True,
        independent_raster_ordinary_targets=True,actual_native_gp_epoch=str(field.time.values))
