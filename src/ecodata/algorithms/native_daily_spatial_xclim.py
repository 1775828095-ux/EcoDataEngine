"""Small daily UTC model grids may be handled before an actual Xclim consumer."""
import numpy as np

from ecodata.core.exceptions import SchemaError

KEY = "_actual_native_daily_spatial_before_xclim"


def source(context, *, holes=False):
    from .raster_reconstruction_task import _utc_declared

    if context.parameters.get(KEY) is not True:
        return None
    if len(context.sources)!=1:
        raise SchemaError("Native daily spatial processing needs a single verified model")
    ds=context.sources[0].dataset
    f=ds[context.variable]
    if f.attrs.get("physical_variable") not in {"air_temperature","temperature"}:
        return None  # The reviewed extension does not alter other physical tasks.
    from .station_series import _not_protected
    _not_protected(ds,f)
    name=(f.time.attrs.get("bounds") or f.time.encoding.get("bounds")) if "time" in f.coords else None
    edges=ds.get(name) if name else None
    if (f.dims!=("time","lat","lon") or set(f.coords)!=set(f.dims) or f.sizes["time"]<2 or f.size>2_000_000
            or ds.attrs.get("crs")!="EPSG:4326" or not ds.attrs.get("source_id")
            or ds.attrs.get("source_role") not in {"simulation","forecast","model_estimate"}
            or ds.attrs.get("split") in {"test","holdout","acceptance"}
            or f.attrs.get("spatial_semantics") not in {"grid_estimate","cell_mean"}
            or f.attrs.get("physical_variable") not in {"air_temperature","temperature"}
            or f.attrs.get("units")!="K" or not f.attrs.get("physical_definition")
            or f.attrs.get("temporal_semantics")!="interval_mean" or not _utc_declared(ds,f)
            or f.time.dtype.kind!="M" or edges is None or edges.dims[0]!="time"
            or edges.shape!=(f.sizes["time"],2) or edges.dtype.kind!="M"):
        raise SchemaError("Daily spatial statistics need genuine native UTC daily model temperature and explicit bounds")
    start,end=edges.values.T
    if (np.isnat(edges).any() or not np.array_equal(start,f.time.values)
            or not np.array_equal(start,start.astype("datetime64[D]"))
            or not np.all(end-start==np.timedelta64(1,"D")) or not np.array_equal(start[1:],end[:-1])):
        raise SchemaError("Daily spatial statistics need actual contiguous UTC midnight-to-midnight model days")
    if any(key in ds.attrs for key in ("fusion_method","bias_adjustment_applied")) or any(
            key in f.attrs for key in ("recovery_mask","ancillary_variables","uncertainty_variable")):
        raise SchemaError("Daily spatial statistics must not reuse unrelated or stale uncertainty and estimate masks")
    if holes:
        if bool(np.isfinite(f.values).all()):
            return None  # Let the existing unchanged complete-grid path pass original data onward.
        from .raster_gap_prediction import isolated_interior_grid_gaps

        if f.attrs["spatial_semantics"]!="grid_estimate" or not isolated_interior_grid_gaps(ds,context.variable):
            raise SchemaError("Cubic calendar recovery needs sparse isolated interior gaps in model centre estimates; do not extrapolate")
    elif not np.isfinite(f).all():
        raise SchemaError("Native daily bilinear statistics require a complete original grid before spatial interpolation")
    return ds,edges


def verify_target(context, ds):
    for axis,wanted in (("lat",context.target_lat),("lon",context.target_lon)):
        src=np.asarray(ds[axis])
        t=np.asarray(wanted,dtype=float)
        if (src.ndim!=1 or len(src)<3 or t.ndim!=1 or len(t)<2 or not np.isfinite(src).all()
                or not np.isfinite(t).all() or not np.all(np.diff(t)>0) or not np.all(np.diff(src)>0)
                or t.min()<src.min() or t.max()>src.max()):
            raise SchemaError("Daily bilinear centres must be ordered and inside a genuinely supported grid")
    if (np.array_equal(ds.lat,context.target_lat) and np.array_equal(ds.lon,context.target_lon)):
        raise SchemaError("Daily bilinear grid already matches the requested centres")
