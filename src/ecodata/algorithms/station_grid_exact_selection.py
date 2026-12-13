"""An exact native daily model selection uses each phase's own real station clock."""
import numpy as np
import pandas as pd

from .native_nearest_edk import _identity, _protected, _ROLE_LABELS, _PROTECTED
from .station_grid_fusion import _daily, canonical_daily_bounds, declared_utc_day, GRID_SUPPORTS

OPERATION="bridge.select_time"
CONSUMERS={"fusion.station_grid_ratio","fusion.station_grid_monthly_ratio","fusion.station_grid_affine"}
RECEIPT="verified_native_daily_exact_selection"


def native(grid,var):
    source=canonical_daily_bounds(grid)
    _daily(source,var)
    declared_utc_day(source,var)
    f=source[var]
    model={"model","simulation","historical_simulation","forecast","model_estimate"}
    if (not _identity(source) or _protected(source.attrs,f.attrs)
            or source.attrs.get("source_role") not in model
            or f.attrs.get("source_role",source.attrs["source_role"]) not in model
            or f.attrs.get("spatial_semantics") not in GRID_SUPPORTS
            or not f.attrs.get("physical_definition")
            or min(f.shape[1:])<2 or f.size>2_000_000 or not bool(np.isfinite(f).all())
            or any(a.get(k) for a in (source.attrs,f.attrs)
                   for k in ("algorithm_id","bias_adjustment_applied","calibration_signature","fusion_method","recovery_mask"))
            or any(k in source and np.isin(np.char.lower(np.char.strip(np.asarray(source[k]).astype(str))),
                           list(_PROTECTED)).any() for k in _ROLE_LABELS)):
        raise ValueError("Exact station selection requires the original finite modeled daily grid and no held dates")
    return source


def selected_grid(raw,station,var,requested=None):
    if requested is not None:
        if not isinstance(requested,(list,tuple)) or len(requested)!=len(station.time):
            raise ValueError("The explicit model selection must equal every actual application station day")
        labels=pd.DatetimeIndex(pd.to_datetime(requested,errors="raise"))
        if labels.tz is not None or labels.hasnans or not np.array_equal(labels.values,station.time.values):
            raise ValueError("The explicit model selection must equal every actual application station UTC label")
    at=raw.indexes["time"].get_indexer(station.time.values)
    if np.any(at<0) or not np.array_equal(raw.time_bounds.values[at],station.time_bounds):
        raise ValueError("Exact selection cannot guess or alter independent station/model daily intervals")
    result=raw.isel(time=at)
    _daily(result,var)
    return result


def actual(product,expected,var):
    from .station_grid_workflow import _METADATA

    result=canonical_daily_bounds(product)
    a,b=result[var],expected[var]
    if (not _identity(result) or _identity(result)!=_identity(expected) or a.dims!=b.dims
            or any(not np.array_equal(a[n],b[n]) for n in b.dims)
            or not np.array_equal(result.time_bounds,expected.time_bounds)
            or not np.array_equal(a.values,b.values,equal_nan=True)
            or any(a.attrs.get(k)!=b.attrs.get(k) for k in _METADATA)):
        raise ValueError("Live selection changed model values, original geometry or actual UTC interval support")
    return result
