"""Keep the three real clock supports separate for an executed hourly site repair."""
import numpy as np

from ecodata.core.exceptions import SchemaError

H=np.timedelta64(1,"h")
D=np.timedelta64(1,"D")
HOUR_AXIS="hour_median_input_hour"
HOUR_MASK="hour_median_original_hour_recovery"
HOUR_BOUNDS="hour_median_input_hour_bounds"
DAY_AXIS="hour_median_input_day"
DAY_MASK="hour_median_day_has_recovered_hour"
DAY_BOUNDS="hour_median_input_day_bounds"
PERIOD_COUNT="hour_median_contributing_recovered_day_count"


def _scoped(data,offset=-1):
    if len(data.history)<abs(offset):
        return None
    last=data.history[offset]
    known={
        "baseline.temporal_hour_median":"hour_median",
        "baseline.temporal_calendar_knn":"calendar_knn",
    }
    if type(last.parameters.get("filled")) is not int or last.parameters["filled"]<=0:
        return None
    return known.get(last.method)


def _labels(prefix):
    return tuple(v.replace("hour_median",prefix,1) for v in (HOUR_AXIS,HOUR_MASK,HOUR_BOUNDS,DAY_AXIS,DAY_MASK,DAY_BOUNDS,PERIOD_COUNT))


def carry_daily_mean(data,out,var,source_bounds,target_bounds):
    from ecodata.algorithms.raster_reconstruction_task import _utc_declared

    if not (prefix := _scoped(data)):
        return
    hour_axis,hour_mask,hour_bounds,day_axis,day_mask,day_bounds,period_count=_labels(prefix)
    source=data.dataset
    a=source[var]
    if (a.dims!=("time",) or out[var].dims!=("time",) or not _utc_declared(source,a)
            or not np.all(source_bounds[:,1]-source_bounds[:,0]==H)
            or not np.all(target_bounds[:,1]-target_bounds[:,0]==D)):
        return  # This keeps all other mean/hourly paths unchanged.
    raw=a.attrs.get("recovery_mask")
    mask=source.get(raw)
    if (mask is None or mask.dims!=("time",) or mask.dtype.kind not in "biu"
            or not np.isin(mask.values,[0,1]).all() or int(mask.sum())!=data.history[-1].parameters["filled"]
            or np.isnat(source_bounds).any() or np.isnat(target_bounds).any()):
        raise SchemaError("Actual station hourly repair lineage requires its exact original hourly mask and bounds")
    loc=np.searchsorted(source_bounds[:,0],target_bounds)
    if (not np.all(loc[:,1]-loc[:,0]==24) or not np.array_equal(source_bounds[loc[:,0],0],target_bounds[:,0])
            or not np.array_equal(source_bounds[loc[:,1]-1,1],target_bounds[:,1])):
        raise SchemaError("Each recorded station mean must account for exactly 24 original supported UTC hours")
    cumulative=np.r_[0,np.cumsum(mask.values,dtype=np.int64)]
    has=(cumulative[loc[:,1]]-cumulative[loc[:,0]])>0
    if any(v in source or v in out for v in (hour_axis,hour_mask,hour_bounds,day_mask)):
        raise SchemaError("Cannot overwrite existing station interval lineage")
    out[hour_mask]=mask.rename({"time":hour_axis}).astype("uint8")
    out[hour_bounds]=((hour_axis,f"{prefix}_bound_edge"),source_bounds)
    out[hour_axis].attrs.update(bounds=hour_bounds,time_basis="UTC")
    out[hour_axis].encoding.pop("bounds",None)
    out[day_mask]=("time",(has & np.isfinite(out[var].values)).astype("uint8"))
    attrs=out[var].attrs
    attrs.pop("recovery_mask",None)
    attrs.update({f"{prefix}_original_hour_mask":hour_mask,f"{prefix}_recovered_day_mask":day_mask})


def carry_complete_periods(data,out,var,periods):
    if not (prefix:=_scoped(data,-2)):
        return
    hour_axis,hour_mask,hour_bounds,day_axis,day_mask,day_bounds,period_count=_labels(prefix)
    if (data.history[-1].parameters.get("frequency") not in {"1D","D"}
            or data.dataset[var].attrs.get(f"{prefix}_recovered_day_mask")!=day_mask):
        return
    source=data.dataset
    if source[var].dims!=("time",) or out[var].dims!=("time",):
        raise SchemaError("Actual station hourly repair provenance is limited to a located single-site series")
    days=source.get(day_mask)
    if (days is None or days.dims!=("time",) or not np.isin(days.values,[0,1]).all()
            or hour_mask not in source or hour_bounds not in source):
        raise SchemaError("Expected real daily recovery from actual hourly intervals before period statistics")
    dates=source.time.values
    starts,ends,counts=periods
    l=np.searchsorted(dates,starts.values);r=np.searchsorted(dates,ends.values)
    if not np.array_equal(r-l,counts):
        raise SchemaError("Station recovery ancestry does not cover the actual verified calendar periods")
    pref=np.r_[0,np.cumsum(days.values,dtype=np.int64)]
    if any(v in out for v in (hour_mask,hour_bounds,day_axis,day_mask,day_bounds,period_count)):
        raise SchemaError("Cannot overwrite original station recovery evidence at calendar aggregation")
    out[hour_mask]=source[hour_mask]
    out[hour_bounds]=source[hour_bounds]
    out[day_mask]=days.rename({"time":day_axis})
    out[day_bounds]=((day_axis,f"{prefix}_bound_edge"),source.time_bounds.values)
    out[day_axis].attrs.update(bounds=day_bounds,time_basis="UTC")
    out[day_axis].encoding.pop("bounds",None)
    out[period_count]=("time",(pref[r]-pref[l]).astype(np.int32))
    out[var].attrs[f"{prefix}_affected_days_per_calendar_period"]=period_count
    out[var].attrs.pop("recovery_mask",None)
