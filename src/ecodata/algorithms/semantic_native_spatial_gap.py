"""Same-footprint cubic recovery after actual, fully supported native UTC aggregation."""
import numpy as np

KEY = "_verified_semantic_native_spatial_gap"

def proof(context, output):
    """Record whether actual original hourly windows exactly partition each emitted bin."""
    from .raster_gap_prediction import isolated_interior_grid_gaps
    from .raster_reconstruction_task import _utc_declared

    bundle=context.sources[0]
    source=bundle.dataset
    var=context.variable
    raw, final=source[var], output[var]
    if (bundle.history or raw.dims!=("time","lat","lon") or raw.size>2_000_000
            or not 2<=raw.sizes["time"]<=512 or final.sizes.get("time",0)>64
            or source.attrs.get("source_role") not in {"forecast","simulation","model"}
            or not source.attrs.get("source_id")
            or raw.attrs.get("physical_variable")!="air_temperature" or raw.attrs.get("units")!="K"
            or raw.attrs.get("spatial_semantics") not in {"cell_mean","grid_estimate"}
            or raw.attrs.get("temporal_semantics")!="interval_mean"
            or not _utc_declared(source,raw)
            or any(raw.attrs.get(k) or source.attrs.get(k) for k in
                   ("recovery_mask","ancillary_variables","uncertainty_variable","areal_support_status"))
            or any(name in source for name in ("uncertainty","grid_gap_recovered"))
            or not final.isnull().any()):
        return None
    try:
        intervals=_bounds(source)
        bins=_bounds(output)
        names=[source[axis].attrs.get("bounds") or source[axis].encoding.get("bounds") for axis in ("lat","lon")]
        if None in names or set(source.data_vars)!={var,"time_bounds",*names}:
            return None
        if any(name not in output or not source[name].variable.equals(output[name].variable) for name in names):
            return None
        hour=np.timedelta64(1,"h")
        width=(bins[0,1]-bins[0,0])/hour
        if (not 2<=width<=24 or width!=int(width) or not np.all(intervals[:,1]-intervals[:,0]==hour)
                or len(intervals)!=int(width)*len(bins)
                or not np.array_equal(intervals[::int(width),0],bins[:,0])
                or not np.array_equal(intervals[int(width)-1::int(width),1],bins[:,1])
                or not np.array_equal(output.time,bins[:,1])
                or not any(np.array_equal(source.time,intervals[:,j]) for j in (0,1))
                or not isolated_interior_grid_gaps(output,var)):
            return None
        present=np.isfinite(raw.values)
        gap=(~present.reshape((len(bins),int(width),*raw.shape[1:])).all(axis=1))
        if (not np.array_equal(gap,final.isnull().values) or np.isinf(raw.values).any()
                or np.any(raw.values[present]<=0)):
            return None
        return dict(actual_original_hourly_windows=len(intervals),period_hours=int(width),original_aggregate_holes=int(gap.sum()))
    except (ValueError,TypeError,IndexError,KeyError):
        return None

def _bounds(ds):
    clock=ds.time
    name=clock.attrs.get("bounds") or clock.encoding.get("bounds")
    b=ds[name]
    v=b.values
    if (name!="time_bounds" or clock.dtype.kind!="M" or np.isnat(clock.values).any()
            or b.dtype.kind!="M" or b.dims[0]!="time" or v.shape!=(clock.size,2)
            or np.isnat(v).any() or np.any(v[:,1]<=v[:,0]) or not np.array_equal(v[:-1,1],v[1:,0])):
        raise ValueError("Cubic recovery needs true positive contiguous declared UTC intervals")
    return v

def eligible(context, ds):
    """Only a live verified semantic parent from this executor may opt in."""
    from .raster_gap_prediction import isolated_interior_grid_gaps
    from .raster_reconstruction_task import _utc_declared,grid_edges

    info=context.parameters.get(KEY)
    if not info:
        return False
    field=ds[context.variable]
    event=context.sources[0].history[-1] if context.sources[0].history else None
    if (event is None or event.method!="temporal.semantic_resample"
            or event.parameters.get("extrapolation") is not False
            or event.parameters.get("temporal_semantics")!="mean"
            or field.attrs.get("temporal_semantics")!="interval_mean"
            or ds.attrs.get("crs")!="EPSG:4326" or not _utc_declared(ds,field)
            or not isolated_interior_grid_gaps(ds,context.variable)
            or field.sizes["lat"]*field.sizes["lon"]>4096
            or field.attrs.get("units")!="K" or field.attrs.get("physical_variable")!="air_temperature"
            or info["original_aggregate_holes"]!=int(field.isnull().sum())):
        raise ValueError("Bounded cubic recovery needs actual original isolated gaps in the live native UTC means")
    intervals=_bounds(ds)
    if (len(intervals)*info["period_hours"]!=info["actual_original_hourly_windows"]
            or not np.all(intervals[:,1]-intervals[:,0]==info["period_hours"]*np.timedelta64(1,"h"))
            or not any(np.array_equal(ds.time,intervals[:,j]) for j in (0,1))):
        raise ValueError("Cubic recovery cannot move or fabricate native UTC averaging intervals")
    missing=field.isnull().values
    diagonal=(missing[:,:-2,:-2]|missing[:,:-2,2:]|missing[:,2:,:-2]|missing[:,2:,2:])
    if np.any(missing[:,1:-1,1:-1]&diagonal):
        raise ValueError("Bounded cubic native means require real surrounding cardinal and diagonal donors")
    for axis,goal in (("lat",context.target_lat),("lon",context.target_lon)):
        if not (ds[axis].attrs.get("bounds") or ds[axis].encoding.get("bounds")) or (
            goal is not None and not np.array_equal(ds[axis],goal)):
            raise ValueError("Bounded cubic recovery must use the original declared fixed native footprint")
        edges=grid_edges(ds,axis)
        if axis=="lat":
            if edges[0]<-80 or edges[-1]>84 or edges[0]<0<=edges[-1]:
                raise ValueError("Bounded native mean recovery requires one geographic hemisphere")
        elif edges[0]<-180 or edges[-1]>=180 or len(set(np.floor((edges+180)/6)))!=1:
            raise ValueError("Bounded native mean recovery requires one geographic projection zone")
    return True
