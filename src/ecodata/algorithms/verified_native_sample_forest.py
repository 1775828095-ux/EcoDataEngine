"""Carry verified live native model samples, never measurements, to a forecast grid."""
import numpy as np
import xarray as xr

from .native_nearest_edk import _identity, _protected, _PROTECTED, _ROLE_LABELS
from .raster_reconstruction_task import _utc_declared
from .station_rf_native_roles import _is_surface

SAMPLE="bridge.grid_to_points"
GRID="bridge.points_to_grid"
SAMPLES="_verified_original_native_model_points"
PREDICTOR="actual_verified_native_sampled_model_centres"
MODES={"simulation","forecast","model_estimate"}


def _geometry(grid,epoch):
    t=grid.coords.get("time")
    return (_geometry_role(grid) and t is not None and not t.dims and t.dtype.kind=="M"
            and t.values==epoch and _utc_declared(grid,t)
            and not t.attrs.get("bounds") and not t.encoding.get("bounds"))


def _geometry_role(grid):
    return (grid.attrs.get("source_role")=="target_geometry" and grid.attrs.get("crs")=="EPSG:4326"
            and bool(_identity(grid)) and not _protected(grid.attrs) and not grid.data_vars)


def native_samples(context,original,samples,method):
    if (method!="linear" or len(context.sources)!=2 or context.sources[0].history
            or context.validation_reference is not None
            or any(context.parameters.get(k) is not None for k in ("points_lat","points_lon"))):
        return None
    ds=context.sources[0].dataset
    geometry=context.sources[1].dataset
    f=samples[context.variable]
    # No range correction, averaged support, role-alias or pressure collapse.
    if (not _is_surface(ds,original) or ds.attrs.get("crs")!="EPSG:4326"
            or ds.attrs.get("source_role") not in MODES
            or original.attrs.get("source_role",ds.attrs.get("source_role")) not in MODES
            or original.attrs.get("spatial_semantics")!="grid_estimate"
            or original.attrs.get("data_kind") not in (None,"","continuous")
            or not original.attrs.get("physical_variable") or not original.attrs.get("units")
            or not _geometry(geometry,original.time.values) or _identity(ds)==_identity(geometry)
            or set(geometry.coords)!={"lat","lon","time"}
            or not _identity(ds) or _protected(ds.attrs,original.attrs)
            or original.size>4096 or not np.isfinite(original).all() or not 4<=f.size<=4096
            or f.dims!=("point",) or not np.isfinite(f).all()):
        return None
    for name in _ROLE_LABELS:
        if name in ds and (ds[name].size>4096 or np.isin(np.char.lower(np.char.strip(
                ds[name].values.astype(str))),list(_PROTECTED)).any()):
            return None
    for axis,a in (("lat",90),("lon",180)):
        values=original[axis].values
        points=f[axis].values
        if (not np.all(np.diff(values)>0.) or abs(values).max()>a
                or points.min()<values.min() or points.max()>values.max()):
            return None
    if len(np.unique(np.column_stack([f.lat.values,f.lon.values]),axis=0))!=f.size:
        return None
    return dict(epoch=str(original.time.values),geometry=_identity(geometry), count=f.size)


def native_target(context,source,field,output,method):
    if (len(context.sources)!=2 or method!="linear" or context.validation_reference is not None):
        return None
    history=context.sources[0].history
    event=history[-1] if history else None
    receipt=event.parameters.get(SAMPLES) if event and event.method==SAMPLE else None
    if not receipt:
        return None
    t=field.coords.get("time")
    target=context.sources[1].dataset
    if (field.dims!=("point",) or t is None or t.dims or t.dtype.kind!="M"
            or receipt.get("epoch")!=str(t.values) or receipt.get("count")!=field.size
            or field.attrs.get("spatial_semantics")!="point_estimate" or field.attrs.get("source_role")!="model_estimate"
            or _protected(source.attrs,field.attrs) or not _identity(source) or not _geometry(target,t.values)
            or _identity(target) in {_identity(source),receipt.get("geometry")}
            or set(target.coords)!={"time","lat","lon"}
            or not _is_surface(output,output[context.variable]) or output.time.values!=t.values
            or len(target.lat)*len(target.lon)>4096 or not np.isfinite(output[context.variable]).all()
            or not all(np.array_equal(target[axis],output[axis]) for axis in ("lat","lon"))):
        return None
    from .bridges import PointsToGridBridge

    # The actual sampling points enclose new raster centres; no padding/extrapolation.
    PointsToGridBridge()._require_level_footprint(context,source,"Live original native modeled point samples")
    return dict(epoch=str(t.values),sample_geometry=receipt["geometry"],target_geometry=_identity(target))


def consume(context,actual):
    if actual.get("algorithm")!=GRID or len(context.sources)!=1:
        return None
    bundle,=context.sources
    event=bundle.history[-1] if bundle.history else None
    if event is None or event.method!=GRID:
        return None
    receipt=(actual.get("report") or {}).get(PREDICTOR)
    if not isinstance(receipt,dict) or event.parameters.get(PREDICTOR)!=receipt or len(bundle.history)!=2:
        return None
    sample=bundle.history[-2]
    proof=sample.parameters.get(SAMPLES) if sample.method==SAMPLE else None
    ds=bundle.dataset;f=ds.get(context.variable)
    target=context.parameters.get("target_grid")
    if (not proof or f is None or not _is_surface(ds,f) or receipt.get("epoch")!=str(f.time.values)
            or receipt.get("sample_geometry")!=proof.get("geometry") or ds.attrs.get("crs")!="EPSG:4326"
            or _protected(ds.attrs,f.attrs) or context.validation_reference is not None
            or f.attrs.get("source_role")!="model_estimate" or f.attrs.get("spatial_semantics")!="grid_estimate"
            or not np.isfinite(f).all() or not isinstance(target,xr.Dataset) or not _geometry(target,f.time.values)
            or receipt.get("target_geometry")!=_identity(target)
            or any(not np.array_equal(target[k],f[k]) for k in ("lat","lon"))):
        return None
    # No measurement or independent weather may reuse either geometry identity.
    distinct={_identity(ds),receipt["sample_geometry"],receipt["target_geometry"]}
    if len(distinct)!=3 or any(_identity(x) in distinct for x in (context.observations,*context.auxiliaries) if x is not None):
        return None
    return receipt
