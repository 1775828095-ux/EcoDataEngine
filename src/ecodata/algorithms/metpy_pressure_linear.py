"""Interpolating real instantaneous UTC states at one actual selected pressure."""
import numpy as np
import pandas as pd
from pyproj import CRS

from ecodata.core.exceptions import SchemaError
from .pressure_plane import _pressure_axes,_verified_values
from .raster_reconstruction_task import _utc_declared,grid_edges
from .station_series import _not_protected


def checked_metpy_pressure_linear(context):
    if len(context.sources)!=1:
        return None
    bundle,=context.sources
    ds=bundle.dataset
    field=ds.get(context.variable)
    latest=bundle.history[-1] if bundle.history else None
    actual=latest is not None and latest.method=="vertical.metpy"
    declared=ds.attrs.get("algorithm_id")=="vertical.metpy"
    if not actual and not declared:
        return None
    if not actual or field is None:
        raise SchemaError("Pressure temporal linear requires the actual live MetPy execution receipt")
    axes=_pressure_axes(field)
    if len(axes)!=1 or "z" in field.coords:
        raise SchemaError("Pressure temporal linear requires one physical pressure axis")
    p,=axes
    value=_verified_values(p)
    if (value.size!=1 or p.dims!=(p.name,) or
            field.dims!=("time",p.name,"lat","lon")
            or set(field.coords)!=set(field.dims)
            or latest.parameters.get("vertical_coordinate")!=p.name
            or latest.parameters.get("target_levels")!=[float(value.item())]
            or latest.parameters.get("output_unit")!=p.attrs["units"]):
        raise SchemaError("Pressure temporal linear needs the one actually selected MetPy pressure, not an unselected volume")
    _not_protected(ds,field)
    if (not _utc_declared(ds,field) or field.time.dtype.kind!="M"
            or ds.time.attrs.get("bounds") or ds.time.encoding.get("bounds")
            or {"time_bounds","time_bnds"} & set(ds.variables)
            or field.attrs.get("temporal_semantics")!="instantaneous"
            or not all(field.attrs.get(k) for k in ("units","physical_variable"))
            or ds.attrs.get("source_role") not in {"model_estimate","simulation","forecast"}
            or not ds.attrs.get("source_id") or not ds.attrs.get("crs")
            or not CRS.from_user_input(ds.attrs["crs"]).equals(CRS.from_epsg(4326))
            or field.size>2_000_000 or not np.isfinite(field.values).all()):
        raise SchemaError("Pressure temporal linear requires finite original instantaneous UTC model states, not intervals or measurements")
    footprint={}
    for axis,requested in (("lat",context.target_lat),("lon",context.target_lon)):
        axis_data=field[axis]
        if (axis_data.dims!=(axis,) or len(axis_data)<2
                or not np.isfinite(axis_data.values).all() or not np.all(np.diff(axis_data.values)>0)
                or requested is not None and not np.array_equal(requested,axis_data.values)):
            raise SchemaError("Pressure temporal linear must retain its original spatial footprint")
        key=axis_data.attrs.get("bounds") or axis_data.encoding.get("bounds")
        if key:
            grid_edges(ds,axis)
            footprint[axis]=key
    geo=context.parameters.get("target_grid")
    if geo is not None:
        if (any(k not in geo.coords or not np.array_equal(geo[k].values,field[k].values) for k in ("lat","lon"))
                or "time" in geo.coords or not geo.attrs.get("crs") or not CRS.from_user_input(geo.attrs["crs"]).equals(CRS.from_epsg(4326))):
            raise SchemaError("Pressure temporal linear must retain its original spatial footprint and CRS")
        for ax,key in footprint.items():
            gname=geo[ax].attrs.get("bounds") or geo[ax].encoding.get("bounds")
            if gname and (gname not in geo or not np.array_equal(geo[gname],ds[key])):
                raise SchemaError("Pressure temporal linear cannot change original physical cell boundaries")
    targets=context.parameters.get("raster_target_times")
    if (not isinstance(targets,(tuple,list)) or not targets or
            not all(isinstance(t,str) and len(t)>12 and ":" in t for t in targets)):
        raise SchemaError("Pressure temporal linear requires explicit real UTC requests")
    ticks=pd.DatetimeIndex(field.time.values)
    wish=pd.DatetimeIndex(targets)
    if (len(ticks)<2 or ticks.hasnans or not ticks.is_unique or not ticks.is_monotonic_increasing
            or wish.hasnans or wish.tz is not None or not wish.is_unique or not wish.is_monotonic_increasing
            or wish[0]<ticks[0] or wish[-1]>ticks[-1]
            or len(wish)*field.sizes["lat"]*field.sizes["lon"]>2_000_000):
        raise SchemaError("Pressure temporal linear requests must be bracketed by genuine native UTC labels")
    new=int((~wish.isin(ticks)).sum())
    if not new:
        raise SchemaError("No new pressure time estimates; use exact UTC selection for these existing labels")
    if any(key in field.attrs for key in ("recovery_mask","ancillary_variables","uncertainty_variable")):
        raise SchemaError("Pressure temporal linear cannot discard mandatory native recovery or uncertainty provenance")
    source=ds.isel({p.name:0},drop=False)
    return source,p.name,footprint,new


def metpy_pressure_linear_output(context,proof,started,plugin,time_field):
    from .open_source_spatial import finish

    ds,pressure,footprints,new=proof
    variable=context.variable
    interpolated=time_field(ds[variable],context.parameters["raster_target_times"],"linear").to_dataset(name=variable)
    interpolated.attrs=dict(ds.attrs)
    interpolated=interpolated.assign_coords({pressure:ds[pressure]})
    interpolated.time.attrs.update(time_basis="UTC",timezone="UTC")
    for axis,name in footprints.items():
        interpolated[name]=ds[name]
        interpolated[axis].attrs["bounds"]=name
    provenance=dict(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
    interpolated.attrs.update(provenance)
    interpolated[variable].attrs.update(provenance)
    return finish(context,plugin.spec,interpolated,dict(method="linear",reference_used=False,
        selected_actual_pressure=float(ds[pressure].item()),pressure_unit=ds[pressure].attrs["units"],
        temporal_extrapolation=False,new_actual_requested_UTC_instants=new,
        discarded_native_sigma_not_propagated=True),started)
