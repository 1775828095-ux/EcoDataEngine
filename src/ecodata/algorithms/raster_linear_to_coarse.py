"""Linear time estimate of one unchanged native area, for a same-epoch coarse constraint."""
import numpy as np
import pandas as pd

KEY = "_verified_native_raster_linear_coarse_consumer"
DETAIL_KEY = "_verified_native_area_raster_linear_detail_consumer"
DETAIL_CLOCK = "verified_native_detail_area_raster_linear_utc_donors"
CLOCK = "native_footprint_instantaneous_temporal_estimate"


def scope(context, targets):
    detail=context.parameters.get(DETAIL_KEY) is True
    if not detail and context.parameters.get(KEY) is not True:
        return None
    from .native_nearest_edk import _identity, _protected
    from .raster_reconstruction_task import _utc_declared, grid_edges
    from ecodata.spatial.regridding import uses_unverified_centre_support

    source, = context.sources
    ds = source.dataset
    var = context.variable
    field = ds[var]
    clock = field.time
    if (field.dims != ("time", "lat", "lon") or set(field.coords) != set(field.dims)
            or field.attrs.get("temporal_semantics") != "instantaneous" or clock.dtype.kind != "M"
            or clock.attrs.get("bounds") or clock.encoding.get("bounds") or {"time_bounds", "time_bnds"} & set(ds)
            or ds.attrs.get("crs") != "EPSG:4326" or not _utc_declared(ds, field)
            or field.attrs.get("spatial_semantics") != "cell_mean" or uses_unverified_centre_support(ds, var)
            or ds.attrs.get("source_role") not in {"model", "simulation", "forecast", "model_estimate"}
            or not ds.attrs.get("source_id") or not field.attrs.get("units") or not field.attrs.get("physical_variable")
            or field.size > 2_000_000 or not np.isfinite(field).all()
            or (detail and (source.history or not _identity(ds) or _protected(ds.attrs,field.attrs)
                or any(v is None or not np.array_equal(ds[axis],v)
                       for axis,v in (("lat",context.target_lat),("lon",context.target_lon)))))):
        raise ValueError("Raster-linear area input requires genuine instantaneous UTC modeled cell means, not interval averages or centre estimates")
    names = {}
    for axis in ("lat", "lon"):
        key = ds[axis].attrs.get("bounds") or ds[axis].encoding.get("bounds")
        if not key or key not in ds or ds[key].dims[0] != axis:
            raise ValueError("Raster-linear coarse input needs the original declared spatial cell bounds")
        names[axis] = key
        grid_edges(ds, axis)
    native, want = pd.DatetimeIndex(clock.values), pd.DatetimeIndex(targets)
    if (len(native) < 2 or native.hasnans or not native.is_unique or not native.is_monotonic_increasing
            or (not detail and len(want)!=1) or (detail and (not 1<=len(want)<=96
                or not want.is_unique or not want.is_monotonic_increasing
                or any(not isinstance(t,str) or ":" not in t or len(t)<16 for t in targets)
                or len(want)*field.sizes["lat"]*field.sizes["lon"]>2_000_000))
            or want.hasnans or want.tz is not None or want[0] < native[0] or want[-1] > native[-1]):
        if detail:
            raise ValueError("Raster-linear area queries must be actual UTC and bracketed by native model times")
        raise ValueError("Raster-linear coarse input needs one actual UTC query bracketed by native model times")
    j=native.searchsorted(want,side="left")
    k=np.where(native.take(j)==want,j,j-1)
    return ds, names, native.take(k).values, native.take(j).values


def output(context, out, proof):
    ds, names, left, right = proof
    field = out[context.variable]
    if any(not np.array_equal(out[axis], ds[axis]) for axis in names) or not np.isfinite(field).all():
        raise ValueError("Temporal interpolation cannot change the verified native coarse constraint footprint")
    for axis, key in names.items():
        out[key] = ds[key].variable
        out[axis].attrs["bounds"] = key
        out[axis].encoding.pop("bounds", None)
    out.time.attrs.update(time_basis="UTC", timezone="UTC")
    out["linear_native_left_utc"] = ("time", np.asarray(left,dtype="datetime64[ns]"))
    out["linear_native_right_utc"] = ("time", np.asarray(right,dtype="datetime64[ns]"))
    field.attrs.update(source_role="model_estimate", temporal_estimate_not_observation="true")
    out.attrs.update(source_role="model_estimate")
    return out


def checked_coarse_donors(context, coarse):
    """Only an executed A can assert the exact interval-free B measurement clock."""
    source, = context.sources
    if not source.history or source.history[-1].method != "temporal.raster_linear":
        return None
    if source.history[-1].parameters.get(CLOCK) is not True:
        return None
    ds = source.dataset
    utc = ds.time.values
    ids = [m.attrs.get("source_id") for m in (ds, coarse)]
    observations = coarse[context.variable]
    if (not all(isinstance(i,str) and i.strip() for i in ids) or ids[0].strip().casefold() == ids[1].strip().casefold()
            or coarse.attrs.get("source_role") not in {"measured", "observation", "original_measurement"}
            or observations.attrs.get("temporal_semantics") != "instantaneous"
            or coarse.time.attrs.get("bounds") or coarse.time.encoding.get("bounds")
            or any(k in coarse for k in ("time_bounds", "time_bnds"))):
        raise ValueError("Raster-linear coarse projection needs separately identified actual measured instantaneous coarse support")
    from .raster_reconstruction_task import grid_edges

    requested = context.parameters.get("target_grid")
    if requested is not None:
        for axis in ("lat", "lon"):
            attrs = requested[axis].attrs if axis in requested.coords else {}
            if (axis not in requested.coords or not np.array_equal(requested[axis],ds[axis])
                    or ((attrs.get("bounds") or requested[axis].encoding.get("bounds"))
                        and not np.array_equal(grid_edges(requested,axis),grid_edges(ds,axis)))):
                raise ValueError("Coarse projection target must retain the original raster-linear cell bounds")
    donors = {}
    for name in ("linear_native_left_utc", "linear_native_right_utc"):
        donor = ds.get(name)
        if donor is None or donor.dims or donor.dtype.kind != "M" or np.isnat(donor.values):
            raise ValueError("Missing true native UTC donors for raster-linear coarse projection")
        donors[name] = donor
    if not donors["linear_native_left_utc"].values <= utc <= donors["linear_native_right_utc"].values:
        raise ValueError("Current coarse request must be inside actual fine model UTC donors")
    return donors
