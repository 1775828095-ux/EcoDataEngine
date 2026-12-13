"""A complete calendar statistic cannot be used as an instantaneous donor."""
import numpy as np
import pandas as pd

from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _protected
from .raster_reconstruction_task import _utc_declared
from .xclim_monthly_support import _one_month

A="temporal.xclim_statistics"
B="baseline.temporal_linear"


def complete(context, parent):
    if parent.get("algorithm")!=A or len(context.sources)!=1:
        return None
    b,=context.sources
    ds=b.dataset
    f=ds.get(context.variable)
    prov=parent.get("report") or {}
    last=b.history[-1] if b.history else None
    if (f is None or f.attrs.get("temporal_semantics") not in {"interval_mean","interval_total"}
            or not _one_month(prov.get("target_frequency")) or prov.get("backend")!="xclim"
            or last is None or last.method!=A or last.parameters.get("target_frequency")!=prov["target_frequency"]):
        return None
    name=f.time.attrs.get("bounds") or f.time.encoding.get("bounds") if "time" in f.coords else None
    count=ds.get("contributing_sample_count")
    if (name not in ds or count is None or f.dtype.kind not in "fiu" or not np.isfinite(f).all()
            or _protected(ds.attrs,f.attrs) or not _utc_declared(ds,f) or f.time.dims!=("time",)
            or f.time.dtype.kind!="M" or not 1<=f.sizes["time"]<=512 or np.isnat(f.time.values).any()
            or ds[name].dims[:1]!=("time",) or ds[name].shape!=(f.sizes["time"],2)
            or ds[name].dtype.kind!="M" or count.dims!=f.dims):
        raise SchemaError("Calendar Xclim statistics need original complete UTC periods; not an instantaneous donor")
    time=pd.DatetimeIndex(f.time.values)
    bound=ds[name].values
    end=time+pd.offsets.MonthBegin(1)
    valid=np.asarray((end-time).days)
    count_shape=(len(valid),)+(1,)*(f.ndim-1)
    if (not time.is_unique or not time.is_monotonic_increasing or not (time==time.normalize()).all()
            or not (time.day==1).all() or not np.array_equal(bound[:,0],time.values)
            or not np.array_equal(bound[:,1],end.values)
            or not np.all(count.values==valid.reshape(count_shape))):
        raise SchemaError("Calendar Xclim statistics need their true full months and actual counts, not partial or invented intervals")
    for values in (context.parameters,context.model_constraints):
        for key in ("raster_successor_target_timestamps","raster_target_times","target_times","timestamps"):
            if key in values:
                try:
                    requested=pd.DatetimeIndex(values[key])
                except (ValueError,TypeError,OverflowError) as exc:
                    raise SchemaError("Calendar period statistics cannot supply another timestamp") from exc
                if requested.tz is not None or not requested.equals(time):
                    raise SchemaError("Calendar period statistics cannot be interpolated to another timestamp; use original daily values")
    return dict(status="SKIPPED_NO_NEW_INFORMATION",executed=False,preserved_source_index=0,
                reason="Verified full Xclim calendar periods already contain all requested native statistics; linear gap recovery has nothing to fill",
                reason_code="XCLIM_CALENDAR_PERIOD_ALREADY_COMPLETE",retained_values=int(f.size))
