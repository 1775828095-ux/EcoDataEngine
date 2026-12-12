"""Spatial gaps remain distinct after actual native hourly nearest/linear time repair."""
import numpy as np

KEY="_verified_native_nearest_cubic_repair"

def eligible(context, ds):
    from .raster_gap_prediction import isolated_interior_grid_gaps
    from .raster_reconstruction_task import _utc_declared,grid_edges

    report=context.parameters.get(KEY)
    if not report or report.get("native_hourly_grid") is not True:
        return False
    event=context.sources[0].history[-1] if context.sources[0].history else None
    method=report.get("executed_hourly_parent")
    if method not in {"baseline.temporal_nearest","baseline.temporal_linear"}:
        return False
    v=context.variable
    field=ds[v]
    name=field.attrs.get("recovery_mask")
    marker=ds.get(name)
    time=field.coords.get("time")
    missing=field.isnull().values
    if (event is None or event.method!=method
            or event.parameters.get("method")!=method.rsplit("_",1)[-1]
            or any(report.get(k)!=event.parameters.get(k) for k in
                   ("exact_hourly_UTC","per_original_cell","temporal_extrapolation","filled","remaining_missing"))
            or report.get("exact_hourly_UTC") is not True or report.get("per_original_cell") is not True
            or report.get("retained_values_unchanged") is not True or report.get("temporal_extrapolation") is not False
            or type(report.get("filled")) is not int or report["filled"]<=0
            or report.get("remaining_missing")!=int(missing.sum())
            or ds.attrs.get("crs")!="EPSG:4326" or not ds.attrs.get("source_id")
            or ds.attrs.get("source_role_before_temporal_recovery") not in {"simulation","forecast"}
            or ds.attrs.get("source_role")!="model_estimate" or field.attrs.get("source_role")!="model_estimate"
            or field.attrs.get("physical_variable")!="air_temperature" or field.attrs.get("units")!="K"
            or field.attrs.get("spatial_semantics")!="cell_mean"
            or field.attrs.get("temporal_semantics")!="instantaneous"
            or time is None or time.dtype.kind!="M" or np.isnat(time.values).any() or not _utc_declared(ds,field)
            or "time_bounds" in ds or time.attrs.get("bounds") or time.encoding.get("bounds")
            or not np.all(np.diff(time.values)==np.timedelta64(1,"h"))
            or not isolated_interior_grid_gaps(ds,v) or field.sizes["lat"]*field.sizes["lon"]>4096
            or int(missing.any(axis=(1,2)).sum())>64 or np.any(field.values[~missing]<=0.)
            or name!=v+"__recovered" or marker is None or marker.dims!=field.dims or marker.dtype.kind not in "biu"
            or not np.isin(marker.values,[0,1]).all() or int(marker.sum())!=report["filled"]
            or np.any(marker.values&missing)):
        raise ValueError("Bounded cubic after native hourly recovery needs actual original hourly modeled K, proven distinct temporal and spatial gaps")
    diagonal=(missing[:,:-2,:-2]|missing[:,:-2,2:]|missing[:,2:,:-2]|missing[:,2:,2:])
    if np.any(missing[:,1:-1,1:-1]&diagonal):
        raise ValueError("Native hourly cubic recovery needs isolated original gaps, including diagonal neighbors")
    for axis,goal in (("lat",context.target_lat),("lon",context.target_lon)):
        if not (ds[axis].attrs.get("bounds") or ds[axis].encoding.get("bounds")) or (
            goal is not None and not np.array_equal(ds[axis],goal)):
            raise ValueError("Native hourly cubic must use the original fixed native footprint")
        edges=grid_edges(ds,axis)
        if axis=="lat":
            if edges[0]<-80 or edges[-1]>84 or edges[0]<0<=edges[-1]:
                raise ValueError("Native hourly cubic recovery needs one actual geographic hemisphere")
        elif edges[0]<-180 or edges[-1]>=180 or len(set(np.floor((edges+180)/6)))!=1:
            raise ValueError("Native hourly cubic recovery needs one actual geographic projection zone")
    return method.rsplit("_",1)[-1]
