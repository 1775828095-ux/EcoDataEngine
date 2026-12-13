"""An actual Universal3D plane meets an independent B height contract."""
from dataclasses import replace

import numpy as np
import xarray as xr

from ecodata.core.exceptions import SchemaError
from .live_temporal_geometry import _held
from .native_nearest_edk import _identity, _protected, _PROTECTED
from .raster_reconstruction_task import _utc_declared
from .workflow_station_ports import checked_observation_parent

A="station.pykrige_universal3d"
RESID="fusion.residual"
PCHIP="raster_task.pchip"
RESOURCE="pchip_height_target_grid"
KEY="_executor_live_universal3d_horizontal_root"


def root(records,row,ctx):
    parents=row["parents"]
    mode=row["operation"]
    if not (mode==RESID and len(parents)==2 and records[parents[1]]["operation"]=="source"
            or mode==PCHIP and len(parents)==1 and RESOURCE in ctx.parameters):
        return None
    a=records[parents[0]]
    if a["operation"]!=A or len(a["parents"])!=1:
        return None
    r=records[a["parents"][0]]
    return int(r["parameters"]["source"][6:]) if r["operation"]=="source" else None


def plane(ctx,original,meta,bundle,height,datum):
    d=bundle.dataset;f=d.get(ctx.variable)
    source=original.dataset
    event=bundle.history[-1] if bundle.history else None
    audit=meta.get("report") or {}
    if (original.history or f is None or not event or event.method!=A or event.parameters!=audit
            or meta.get("algorithm")!=A or not _identity(source) or _identity(d)!=_identity(source)
            or _held(d,f) or d.attrs.get("crs")!="EPSG:4326" or d.attrs.get("station_interpolation_origin")!=A
            or f.dims!=("z","lat","lon") or set(f.coords)!={"lat","lon","z","time"} or f.size>65000
            or f.attrs.get("source_role")!="model_estimate" or f.attrs.get("spatial_semantics")!="point_estimate"
            or f.attrs.get("temporal_semantics")!="instantaneous" or not f.attrs.get("physical_definition")
            or not audit.get("training_station_keys") or audit.get("test_used_for_fitting") is not False
            or not np.array_equal(f.z,audit.get("target_elevations_m",()))
            or not datum or f.z.attrs.get("vertical_datum")!=datum or audit.get("verified_metre_vertical_datum")!=datum
            or f.z.attrs.get("units")!="m" or f.z.attrs.get("standard_name")=="air_pressure"
            or not np.isfinite(f.z).all() or len(np.unique(f.z))!=len(f.z) or height not in f.z.values
            or f.time.dims or f.time.dtype.kind!="M" or np.isnat(f.time.values) or not _utc_declared(d,f)
            or audit.get("verified_observation_epoch")!=str(f.time.values)
            or not np.isfinite(f.sel(z=height)).all()):
        raise SchemaError("A horizontal consumer needs the actual live Universal3D metre layer at its verified physical height, datum and UTC")
    return replace(bundle,dataset=d.sel(z=height).drop_vars("kriging_variance",errors="ignore"))


def bind_residual(context,original,meta):
    bg,peer=context.sources;raw=peer.dataset
    if (peer.history or not _identity(raw) or _identity(raw)==_identity(bg.dataset)
            or _identity(raw)==_identity(context.observations)
            or "value" not in raw or not 3<=raw.value.size<=128 or _protected(raw.attrs,raw.value.attrs)
            or {"pressure","pressure_unit"} & set(raw.variables)
            or any(np.isin(np.char.lower(np.char.strip(raw[k].values.astype(str))),
                           list(_PROTECTED if k!="protected" else {"true","yes","1"})).any()
                   for k in ("split","partition","dataset_split","source_role","data_role","protected") if k in raw)
            or raw.attrs.get("temporal_semantics")!="instantaneous"
            or raw.attrs.get("physical_definition")!=bg.dataset[context.variable].attrs.get("physical_definition")
            or "z" not in raw or raw.z.dtype.kind not in "fiu" or not np.isfinite(raw.z).all()
            or raw.z.size==0 or len(np.unique(raw.z.values))!=1
            or not raw.attrs.get("vertical_datum")):
        raise SchemaError("Residual needs independent original same-quantity observations at one stated metre height and datum")
    from .station_level_plane import verify_calibration_height

    height=float(np.asarray(raw.z).flat[0])
    verify_calibration_height(raw,height,purpose="Universal3D residue")
    measured=checked_observation_parent(raw,field_metadata={})
    if measured.value.size!=raw.value.size or not np.all(measured.time.values==bg.dataset.time.values):
        raise SchemaError("Residual measurements must all belong to the same true UTC as the selected Universal3D plane")
    selected=plane(context,original,meta,bg,height,raw.attrs["vertical_datum"])
    return replace(context,sources=(selected,replace(peer,dataset=measured)))


def bind_pchip(context,original,meta):
    source,=context.sources
    raw=source.dataset
    target=context.parameters[RESOURCE]
    prior_grid=context.parameters.get("target_grid")
    if (not isinstance(target,xr.Dataset) or target.data_vars or set(target.coords)!={"time","z","lat","lon"}
            or target.attrs.get("source_role")!="target_geometry" or target.attrs.get("crs")!="EPSG:4326"
            or not _identity(target)
            or _identity(target) in {_identity(x) for x in (raw,prior_grid,context.observations) if hasattr(x,"attrs")}
            or _protected(target.attrs,*(q.attrs for q in target.coords.values()))
            or target.time.dims or target.time.dtype.kind!="M" or not _utc_declared(target,target.time)
            or target.z.dims or target.z.dtype.kind not in "fiu" or not np.isfinite(target.z)
            or target.z.attrs.get("units")!="m" or target.z.attrs.get("standard_name")=="air_pressure"
            or target.time.values.astype("datetime64[ns]")!=raw.time.values.astype("datetime64[ns]")
            or any(target[k].dims!=(k,) or not 2<=target[k].size<=64 or not np.isfinite(target[k]).all()
                    or not (np.diff(target[k])>0).all() or target[k].values[0]<raw[k].values[0]
                    or target[k].values[-1]>raw[k].values[-1] for k in ("lat","lon"))):
        raise SchemaError("PCHIP requires a distinct approved in-domain WGS84 reporting geometry with actual UTC, metre height and datum")
    selected=plane(context,original,meta,source,float(target.z.item()),target.z.attrs.get("vertical_datum"))
    return replace(context,sources=(selected,),target_lat=tuple(target.lat.values),target_lon=tuple(target.lon.values),
                   parameters={**context.parameters,"target_grid":target})
