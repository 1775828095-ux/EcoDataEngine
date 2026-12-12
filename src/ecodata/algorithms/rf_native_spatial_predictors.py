"""Independent original modeled centres as finite same-hour RF features."""
from dataclasses import replace

import numpy as np
import xarray as xr

from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _identity, _protected
from .station_rf_native_roles import _is_surface

RANGE = "constraint.declared_range_projection"
MEDIAN = "spatial.median_filter"
MEAN = "spatial.xarray_mean"
TILE_MEDIAN = "spatial.xarray_median"
MINIMUM = "spatial.xarray_min"
MAXIMUM = "spatial.xarray_max"
STATS = {MEAN: "mean", TILE_MEDIAN: "median", MINIMUM: "min", MAXIMUM: "max", MEDIAN: "local_median"}
CUBIC = "spatial.xarray_cubic"
RASTER_CUBIC = "raster_task.spatial.xarray_cubic"
NEAREST = "spatial.regrid.nearest"
LEGACY_NEAREST_METHODS = frozenset({"raster_task.spatial.nearest", "spatial.nearest"})
BG = frozenset({RANGE, MEDIAN, MEAN, TILE_MEDIAN, MINIMUM, CUBIC})
JOINT = frozenset({MEAN, TILE_MEDIAN, MAXIMUM, RASTER_CUBIC, NEAREST, *LEGACY_NEAREST_METHODS})
METHODS = BG|JOINT
PROOF = "actual_verified_native_spatial_rf_predictor"
BOUND = "_executor_native_spatial_rf_model_proof"

def attest_native(context, dataset, method, report):
    """Composition executor only: compare actual raw field and executed output."""
    from .raster_reconstruction_task import _selection_context
    from .station_rf_pchip_background import attest_nearest_grid, NEAREST_RECEIPT

    source,=context.sources
    if source.history:
        return {}
    f=source.dataset.get(context.variable)
    if method==RASTER_CUBIC and f is not None and f.dims==("time","lat","lon"):
        if f.sizes["time"]!=1:
            return {}
        context=_selection_context(context)
        source,=context.sources
    raw=source.dataset
    f=raw.get(context.variable); q=dataset.get(context.variable)
    if (f is None or q is None or not _is_surface(raw,f) or not _is_surface(dataset,q)
            or f.time.values!=q.time.values or f.size>4096 or q.size>4096
            or not np.isfinite(f).all() or not np.isfinite(q).all() or not _identity(raw)
            or _identity(raw)!=_identity(dataset) or raw.attrs.get("crs")!="EPSG:4326"
            or dataset.attrs.get("crs")!="EPSG:4326" or _protected(raw.attrs,f.attrs,dataset.attrs,q.attrs)
            or f.attrs.get("source_role",raw.attrs.get("source_role")) not in {"forecast","simulation","model_estimate"}
            or f.attrs.get("spatial_semantics")!="grid_estimate"
            or any(not f.attrs.get(k) or f.attrs.get(k)!=q.attrs.get(k) for k in ("units","physical_variable"))
            or any(not np.array_equal(q[axis],wanted) for axis,wanted in
                       (("lat",context.target_lat),("lon",context.target_lon)))):
        return {}
    for axis,lim in (("lat",90.),("lon",180.)):
        for coords in (f[axis],q[axis]):
            if (coords.dims!=(axis,) or coords.dtype.kind not in "fiu"
                    or not np.isfinite(coords).all() or np.max(np.abs(coords.values))>lim
                    or not np.all(np.diff(coords.values)>0.)):
                return {}
    if method in {RANGE, MEDIAN}:
        if any(not np.array_equal(f[axis],q[axis]) for axis in ("lat","lon")):
            return {}
        if method==RANGE:
            if (report.get("declared_bounds")!=[0,1] or report.get("reference_used") is not False
                    or f.attrs["physical_variable"]!="fractional_vegetation_cover" or f.attrs["units"]!="1"
                    or type(n:=report.get("actual_physical_projected_values")) is not int
                    or not 1<=n<=16 or int(((f<0.)|(f>1.)).sum())!=n):
                return {}
            expected=np.clip(f.values,0.,1.)
        else:
            from scipy.ndimage import median_filter

            if (report.get("size")!=3 or report.get("boundary")!="reflect" or report.get("training") is not False):
                return {}
            expected=median_filter(f.values,size=3,mode="reflect")
            if np.array_equal(expected,f.values):
                return {}
        if not np.array_equal(q.values,expected):
            return {}
    elif method in {MEAN,TILE_MEDIAN,MINIMUM,MAXIMUM}:
        # These are arithmetic sample statistics, never area integrations.
        # Verify exact whole disjoint 2x2 native centre sets at authorized bins.
        target=context.parameters.get("target_grid")
        if (not isinstance(target,xr.Dataset) or target.attrs.get("crs")!="EPSG:4326"
                or set(target.coords)!={"lat","lon"} or target.data_vars
                or not _identity(target) or _identity(target)==_identity(raw) or _protected(target.attrs)
                or report.get("method")!=STATS[method]):
            return {}
        for axis in ("lat","lon"):
            native=f[axis].values
            if (f.sizes[axis]!=2*q.sizes[axis] or not np.array_equal(q[axis],target[axis])
                    or not np.allclose(np.diff(native),native[1]-native[0],atol=1e-10,rtol=0)
                    or not np.allclose(native.reshape(-1,2).mean(axis=1),q[axis],atol=1e-10,rtol=0)):
                return {}
        shape=(q.sizes["lat"],2,q.sizes["lon"],2)
        statistic={MEAN:np.mean,TILE_MEDIAN:np.median,MINIMUM:np.min,MAXIMUM:np.max}[method]
        expected=statistic(f.values.reshape(shape),axis=(1,3))
        if not np.allclose(expected,q.values,rtol=0,atol=1e-9):
            return {}
    elif method in {CUBIC, RASTER_CUBIC, NEAREST, *LEGACY_NEAREST_METHODS}:
        if (q.attrs.get("spatial_semantics")!="grid_estimate"
                or (method==RASTER_CUBIC and report.get("boundary_extended_pixels")!=0)
                or not attest_nearest_grid(context,dataset).get(NEAREST_RECEIPT)):
            return {}
        if method in {NEAREST, *LEGACY_NEAREST_METHODS}:
            expected=f.sel(lat=q.lat,lon=q.lon,method="nearest")
            if not np.array_equal(expected.values,q.values):
                return {}
    else:
        return {}
    return {PROOF:dict(producer=method,actual_utc=str(q.time.values),native_modeled_source=_identity(raw),
                      sample_statistic=STATS.get(method),actual_observed_area=False)}


def checked_input(context, method, report):
    """Use only the already executed estimate; never send raw A into B."""
    source,=context.sources; ds=source.dataset; f=ds.get(context.variable)
    proof=report.get(PROOF) or {}
    if (f is None or not _is_surface(ds,f) or not np.isfinite(f).all()
            or proof.get("producer")!=method or proof.get("actual_utc")!=str(f.time.values)
            or proof.get("native_modeled_source")!=_identity(ds) or proof.get("actual_observed_area") is not False
            or _protected(ds.attrs,f.attrs) or not _identity(ds)
            or any(not np.array_equal(ds[axis],wanted) for axis,wanted in
                       (("lat",context.target_lat),("lon",context.target_lon)))):
        raise SchemaError("RF requires the actual verified in-support spatial model/whole native centre statistic at its same UTC")
    view=ds.copy(deep=False)
    from ecodata.spatial.regridding import UNVERIFIED_CENTRE_SUPPORT

    attrs=dict(spatial_semantics="grid_estimate",source_role="model_estimate",
               ecodata_resource_provenance="model_estimate",areal_support_status=UNVERIFIED_CENTRE_SUPPORT,
               spatial_support_basis="Actual upstream model-centre estimates, not observations or new target area")
    if method in STATS:
        attrs["spatial_statistic"]="sample_"+STATS[method]
    view.attrs.update(attrs)
    view[context.variable].attrs=dict(f.attrs,**attrs)
    return replace(context,sources=(replace(source,dataset=view),))
