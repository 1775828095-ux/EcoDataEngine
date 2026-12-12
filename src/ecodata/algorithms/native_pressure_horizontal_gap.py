"""Bounded horizontal repair per original model UTC and per original pressure."""
from dataclasses import replace
import numpy as np

from ecodata.core.exceptions import SchemaError


def prepare(context):
    from .pressure_plane import _pressure_axes, _verified_values
    from .raster_gap_prediction import isolated_interior_grid_gaps
    from .raster_reconstruction_task import _utc_declared, grid_edges

    if len(context.sources)!=1:
        return None
    bundle=context.sources[0]
    d=bundle.dataset
    f=d.get(context.variable)
    if f is None or f.ndim!=4:
        return None
    axes=_pressure_axes(f)
    # Existing MetPy output belongs to the selected-pressure adapter,
    # which validates the live receipt and rejects several selected levels.
    # This extension only accepts original multiple-level cubes.
    if (not axes or (len(axes)==1 and axes[0].size==1)
            or d.attrs.get("algorithm_id")=="vertical.metpy"
            or bundle.history and bundle.history[-1].method=="vertical.metpy"):
        return None
    error="Per-level nearest needs an original WGS84 K pressure field with verified UTC and isolated horizontal gaps"
    if len(axes)!=1 or bundle.history or context.parameters.get("grid_gap_recovery") is not True or context.semantic_type!="continuous":
        raise SchemaError(error)
    p,=axes
    levels=_verified_values(p)
    if (p.dims!=(p.name,) or f.dims!=("time",p.name,"lat","lon")
            or not 2<=len(levels)<=8 or not (np.all(np.diff(levels)<0) or np.all(np.diff(levels)>0))
            or not 2<=f.sizes["time"]<=24 or not 5<=f.sizes["lat"]<=64 or not 5<=f.sizes["lon"]<=64
            or f.size>200_000 or not {"time","lat","lon"}<=set(f.coords) or "z" in f.coords
            or f.dtype.kind!="f" or f.attrs.get("units")!="K" or f.attrs.get("physical_variable")!="air_temperature"
            or f.attrs.get("spatial_semantics")!="grid_estimate" or f.attrs.get("temporal_semantics")!="instantaneous"
            or d.attrs.get("crs")!="EPSG:4326" or not d.attrs.get("source_id")
            or d.attrs.get("source_role") not in {"simulation","forecast","model","model_estimate"}
            or any(str(m.get(k,"")).strip().casefold() in {"validation","holdout","test","acceptance","reference","independent_validation","evaluation","truth","measured","observation"}
                   for m in (d.attrs,f.attrs) for k in ("split","partition","source_role","ecodata_resource_role"))
            or "grid_gap_recovered" in d or "recovery_mask" in f.attrs):
        raise SchemaError(error)
    for axis,task_axis in (("lat",context.target_lat),("lon",context.target_lon)):
        if (d[axis].dims!=(axis,) or not (d[axis].attrs.get("bounds") or d[axis].encoding.get("bounds"))
                or (task_axis is not None and not np.array_equal(d[axis],task_axis))):
            raise SchemaError("Per-level nearest cannot change original known horizontal grid footprints")
        edges=grid_edges(d,axis)
        if ((axis=="lat" and (edges[0]<-80 or edges[-1]>84 or edges[0]<0<=edges[-1])) or
                (axis=="lon" and (edges[0]<-180 or edges[-1]>=180 or len(set(np.floor((edges+180)/6)))!=1))):
            raise SchemaError("Per-level nearest needs one actual native regional zone")
    ticks=f.time
    if (ticks.dims!=("time",) or ticks.dtype.kind!="M" or np.isnat(ticks.values).any()
            or not np.all(np.diff(ticks.values)>np.timedelta64(0,"ns"))
            or not _utc_declared(d,f) or ticks.attrs.get("bounds") or ticks.encoding.get("bounds") or "time_bounds" in d):
        raise SchemaError(error)
    values=f.values
    missing=np.isnan(values)
    if np.isinf(values).any() or not missing.any() or np.any(values[~missing]<=0):
        raise SchemaError(error)
    active=np.flatnonzero(missing.any(axis=(0,2,3)))
    for k in active:
        level=d.isel({p.name:int(k)},drop=False)
        if not isolated_interior_grid_gaps(level,context.variable):
            raise SchemaError("Per-level pressure repair needs real interior model gaps, not extrapolation or shared missing support")
    return d,f,p.name,active,missing


def recover(context,plugin,plan,started):
    from .open_source_spatial import finish
    from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

    raw,field,axis,active,missing=plan
    out=raw.copy(deep=True)
    values=field.values.copy()
    exact=replace(context,parameters=dict(context.parameters,grid_gap_interior_only=True))
    for j in active:
        local=raw.isel({axis:int(j)},drop=False)
        bundle=replace(context.sources[0],dataset=local)
        result=plugin.run(replace(exact,sources=(bundle,)))
        repaired=result.data.dataset
        if (not np.array_equal(repaired[axis].values,local[axis].values)
                or not np.array_equal(repaired.time,local.time)
                or not np.all(np.isfinite(repaired[context.variable]))
                or not np.array_equal(repaired.grid_gap_recovered,missing[:,j])):
            raise SchemaError("Nearest pressure repair lost a physical pressure level, UTC label or supported mask")
        values[:,j]=repaired[context.variable].values
    if not np.array_equal(values[~missing],field.values[~missing]):
        raise SchemaError("Pressure repair must not alter any original valid value")
    out[context.variable]=field.copy(data=values)
    out["grid_gap_recovered"]=(field.dims,missing.astype("uint8"))
    out["grid_gap_recovered"].attrs["long_name"]="Separate same-time same-pressure horizontal nearest estimates"
    sigma=context.parameters.get("uncertainty_variable","uncertainty")
    if sigma!=context.variable and sigma in out and out[sigma].dims==field.dims:
        if out[sigma].attrs.get("uncertainty_kind")=="standard_deviation":
            out[sigma]=out[sigma].where(~out.grid_gap_recovered.astype(bool))
    support=dict(spatial_semantics="grid_estimate",source_role="model_estimate",ecodata_resource_provenance="model_estimate",
                 areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
                 spatial_support_basis="nearest native horizontal centres independently at every original pressure and UTC")
    out.attrs.update(support);out[context.variable].attrs.update(support,recovery_mask="grid_gap_recovered")
    return finish(context,plugin.spec,out,dict(verified_native_pressure_planes=out[axis].size,
        actual_changed_pressure_planes=active.size,grid_gap_recovered_cells=int(missing.sum()),horizontal_per_pressure=True,
        vertical_interpolation=False,boundary_nearest_cells=0,visible_values_preserved=True,reference_used=False),started)
