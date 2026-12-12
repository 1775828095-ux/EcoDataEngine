"""A complete independent live Visible result cannot need same-native gap repair."""
import numpy as np
import pandas as pd

RECEIPT="verified_complete_native_visible_requested_instants"

def matching_output(context, ds, same_spatial_footprint):
    from .raster_reconstruction_task import grid_edges, _utc_declared

    if not same_spatial_footprint:
        return None
    v=context.variable
    roots=context.sources
    if len(roots)!=2 or any(s.history for s in roots):
        return None
    inputs=[s.dataset for s in roots]
    ids=[item.attrs.get("source_id") for item in inputs]
    field=ds[v]
    if (any(not isinstance(i,str) or not i.strip() for i in ids) or len(set(ids))!=2
            or field.dims!=("time","lat","lon") or field.size>180_000 or field.sizes["time"]<3
            or not np.isfinite(field).all()):
        return None
    when=field.time.values
    if when.dtype.kind!="M" or np.isnat(when).any() or not np.all(np.diff(when)==np.timedelta64(1,"h")):
        return None
    for source in inputs:
        f=source[v]
        if (f.dims!=field.dims or f.size>180_000 or source.attrs.get("crs")!="EPSG:4326"
                or source.attrs.get("source_role") not in {"simulation","forecast","model","model_estimate"}
                or f.attrs.get("physical_variable")!="air_temperature" or f.attrs.get("units")!="K"
                or f.attrs.get("temporal_semantics")!="instantaneous"
                or not _utc_declared(source,f) or f.time.dtype.kind!="M" or np.isnat(f.time.values).any()
                or not np.all(np.diff(f.time.values)>np.timedelta64(0,"ns"))
                or not np.isin(when,f.time.values).all() or "time_bounds" in source
                or f.time.attrs.get("bounds") or f.time.encoding.get("bounds") or not np.isfinite(f).all()):
            return None
    for axis in ("lat","lon"):
        if not (ds[axis].attrs.get("bounds") or ds[axis].encoding.get("bounds")):
            return None
        try:
            edges=grid_edges(ds,axis)
        except ValueError:
            return None
        if np.any(np.abs(edges)> (90 if axis=="lat" else 180)):
            return None
    return dict(utc=list(map(str,when)),source_ids=ids)

def noop(context, field, report):
    from .raster_reconstruction_task import _utc_declared, grid_edges
    from ecodata.spatial.regridding import uses_unverified_centre_support

    ds=context.sources[0].dataset
    accepted=report.get(RECEIPT,{})
    ids=accepted.get("source_ids",[])
    if (not accepted or len(ids)!=2 or len(set(ids))!=2 or field is None
            or field.dims!=("time","lat","lon") or field.size>180_000 or field.sizes["time"]<3
            or field.attrs.get("physical_variable")!="air_temperature" or field.attrs.get("units")!="K"
            or field.attrs.get("temporal_semantics")!="instantaneous" or ds.attrs.get("crs")!="EPSG:4326"
            or ds.attrs.get("source_role")!="model_estimate" or not _utc_declared(ds,field)
            or not uses_unverified_centre_support(ds,context.variable) or not np.isfinite(field).all()
            or list(map(str,field.time.values))!=accepted.get("utc")):
        return None
    wanted=context.parameters.get("raster_target_times")
    if wanted is not None:
        try:clock=pd.DatetimeIndex(wanted)
        except (ValueError,TypeError,OverflowError):return None
        if clock.tz is not None or not np.array_equal(clock.values,field.time.values):
            return None
    for axis,target in (("lat",context.target_lat),("lon",context.target_lon)):
        if (target is not None and not np.array_equal(ds[axis],target)) or (
            not (ds[axis].attrs.get("bounds") or ds[axis].encoding.get("bounds"))):
            return None
        try:grid_edges(ds,axis)
        except ValueError:return None
    return dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,
                reason="Actual independent complete Visible UTC grid has no remaining original spatial holes",
                reason_code="FINITE_LIVE_VISIBLE_NATIVE_CLOCK_GRID_HAS_NO_GAPS",preserved_source_index=0,
                cells_to_reconstruct=0,kept_values=int(field.size),native_true_utc_labels=len(field.time),
                actual_native_spatial_bounds_preserved=True,parent_operation="fusion.visible_anchor_residual")
