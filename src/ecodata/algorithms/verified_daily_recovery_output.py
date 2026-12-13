"""Checked same-site daily recovery products for exact clock or monthly consumers."""
import numpy as np
import pandas as pd

from ecodata.algorithms.station_series import _daily_units, _not_protected, _regular_times, _same_station, _station_location
from ecodata.core.exceptions import SchemaError


def verified_daily_recovery_output(context, producer):
    target = context.parameters.get("verified_station_target")
    source, = context.sources
    receipt = source.history[-1] if source.history else None
    if not target or receipt is None or receipt.method != producer:
        return None
    ds = source.dataset
    v = context.variable
    f = ds[v]
    _not_protected(ds,f)
    if (f.dims != ("time","lat","lon") or f.shape[1:] != (1,1) or f.attrs.get("spatial_semantics") != "point"
            or f.attrs.get("physical_variable") != "precipitation_amount" or f.attrs.get("temporal_semantics") != "accumulation"
            or f.attrs.get("units") != "mm/day" or ds.attrs.get("source_role") not in {"model_estimate","forecast","simulation"}
            or f.attrs.get("source_role",ds.attrs["source_role"]) not in {"model_estimate","forecast","simulation"}
            or not np.isfinite(f.values).all() or np.any(f.values < 0.)):
        raise SchemaError("Checked daily continuation needs the original single-site nonnegative modeled daily amounts and complete output")
    site = _station_location(ds,v)
    _same_station(site,target)
    times = _regular_times(ds,f,np.timedelta64(1,"D"))
    _,bounds,_,_ = _daily_units(ds,f,f.attrs["units"],times)
    if producer == "reconstruction.daily_month_mean":
        prior = receipt.parameters.get("verified_calendar_recovery_prior") or {}
        if (prior.get("station_id") != site["entity_id"]
                or prior.get("application_source_id") != site["source_id"]
                or not prior.get("measured_source_id") or prior["measured_source_id"] == site["source_id"]
                or prior.get("used_current_or_scored_labels") is not False
                or prior.get("verified_native_measured_days",0) < 365
                or pd.Timestamp(prior["training_window_end_utc"]) > pd.Timestamp(bounds.values[0,0])):
            raise SchemaError("Monthly climatology continuation needs the actual complete earlier independent measured calendar at the same site")
    key = f.attrs.get("recovery_mask")
    mask = ds.get(key) if key else None
    reported = receipt.parameters.get("filled")
    if (key != v+"__recovered" or mask is None or mask.dims != f.dims or mask.dtype.kind not in "biu"
            or not np.isin(mask.values,[0,1]).all() or type(reported) is not int or reported <= 0
            or int(mask.sum()) != reported):
        raise SchemaError("Checked daily continuation must retain the actual binary recovery-day mask of its direct input")
    return ds,reported


def already_complete_calendar_baseline(context, *, method):
    """Retain the existing modeled days; no calendar movement or newer donor."""
    from ecodata.engines.units import UnitEngine

    if (method not in {"ffill","nearest","nonnegative","month_mean"} or len(context.sources)!=1 or context.semantic_type!="continuous"
            or any(context.parameters.get(key) is not None for key in
                   ("raster_successor_target_timestamps","raster_target_times","target_time_frequency","timestamps","target_grid"))):
        return None
    try:
        producer = "daily_nearest" if method == "month_mean" else "daily_month_mean"
        actual=verified_daily_recovery_output(context, "reconstruction."+producer)
    except (ValueError,TypeError,KeyError,SchemaError):
        return None
    if actual is None:
        return None
    ds,count=actual
    field=ds[context.variable]
    if field.size>4096 or any(wanted is not None and not np.array_equal(ds[axis],wanted)
            for axis,wanted in (("lat",context.target_lat),("lon",context.target_lon))):
        return None
    if method == "nonnegative" and context.model_constraints.get("nonnegative") is not True:
        return None
    units=UnitEngine()
    for key in ("unit","output_unit"):
        if (wanted:=context.model_constraints.get(key)) and not units.equivalent(wanted,field.attrs["units"]):
            return None
    if method == "month_mean":
        return dict(status="SKIPPED_NO_NEW_INFORMATION", executed=False, preserved_source_index=0,
                    reason="同一已定位站点的日最近确已补齐原有缺日，保留 UTC 区间和实际估算标记，不再做月气候补缺",
                    reason_code="VERIFIED_DAILY_NEAREST_ALREADY_COMPLETE_FOR_CALENDAR",
                    retained_values=int(field.size), retained_estimated_days=count,
                    preserved_original_intervals=True, fitted_or_executed=False)
    if method == "nonnegative":
        return dict(status="SKIPPED_NO_NEW_INFORMATION", executed=False, preserved_source_index=0,
                    reason="同站逐日原有模式降水与已核验较早历年补值均已满足明确的非负约束，不重复截零",
                    reason_code="VERIFIED_CALENDAR_RECOVERY_ALREADY_NONNEGATIVE",
                    retained_values=int(field.size), retained_estimated_days=count, preserved_original_intervals=True)
    return dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,preserved_source_index=0,
                reason="原始同站逐日天气记录的缺口已用经核验的更早历年资料补齐，保留每日UTC区间和原填补标记，不重复"
                       + ("向前补缺" if method=="ffill" else "最近邻补缺"),
                reason_code=f"VERIFIED_CALENDAR_RECOVERY_ALREADY_COMPLETE_FOR_{method.upper()}",
                retained_values=int(field.size),retained_estimated_days=count,preserved_original_intervals=True)
