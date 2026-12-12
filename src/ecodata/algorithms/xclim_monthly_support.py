"""Evidence for directly calibrating a checked, complete xclim calendar month."""
from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset

_CONTRACT = "complete_xclim_monthly_support_v1"
_START, _END, _COUNT = "xclim_support_start", "xclim_support_end", "xclim_daily_count"
_REDUCERS = {("mean", "interval_mean"), ("sum", "interval_total")}

def _one_month(frequency):
    try:
        return bool(frequency) and to_offset(frequency) == pd.offsets.MonthBegin(1)
    except (TypeError, ValueError):
        return False

def stamp_monthly_support(dataset, variable, original, frequency, starts, ends, counts):
    """Called only after xclim and its coverage counts were checked against real daily CF intervals."""
    field = dataset[variable]
    if (not _one_month(frequency)
            or (field.attrs.get("statistic"), field.attrs.get("temporal_semantics")) not in _REDUCERS
            or original[variable].attrs.get("temporal_semantics") != field.attrs.get("temporal_semantics")):
        # A parameter-provided interpretation alone is not proof that daily
        # rates, totals and means had the output's scientific meaning.
        return dataset
    result = dataset.assign_coords({
        _START: ("time", starts.values), _END: ("time", ends.values), _COUNT: ("time", counts),
    })
    result[variable].attrs.update(xclim_monthly_support=_CONTRACT,
        xclim_aggregate_source_id=original.attrs.get("source_id") or "",
        xclim_aggregate_resource_role=original.attrs.get("ecodata_resource_role") or "",
        xclim_aggregate_resource_provenance=original.attrs.get("ecodata_resource_provenance") or "",
        xclim_aggregate_time_basis=field.attrs.get("time_basis") or original.attrs.get("time_basis") or "")
    return result

def _one_period_per_selected_month(field):
    """Check carried evidence, not just the shape, date frequency, or physical units."""
    if (field.attrs.get("xclim_monthly_support") != _CONTRACT
            or not _one_month(field.attrs.get("xclim_target_frequency"))
            or (field.attrs.get("statistic"), field.attrs.get("temporal_semantics")) not in _REDUCERS):
        raise ValueError("Monthly xclim calibration requires the same checked calendar aggregation and reducer on both prior fields, not native daily values")
    if any(name not in field.coords or field[name].dims != ("time",) for name in (_START, _END, _COUNT)):
        raise ValueError("Each monthly xclim sample needs its verified start, end and contributing daily count")
    if any(field[name].dtype.kind != "M" for name in ("time", _START, _END)):
        raise ValueError("Monthly xclim calibration requires decoded Gregorian time bounds")
    time = pd.DatetimeIndex(field.time.values)
    ends = (time + pd.offsets.MonthBegin(1)).values
    if (not len(time) or not time.is_unique or not time.is_monotonic_increasing or time.hasnans
            or not time.is_month_start.all() or not (time == time.normalize()).all()
            or not np.array_equal(field[_START].values, time.values)
            or not np.array_equal(field[_END].values, ends)
            or not np.array_equal(field[_COUNT].values, (ends-time.values)/np.timedelta64(1,"D"))):
        raise ValueError("Monthly xclim calibration requires actual complete calendar-month intervals and daily coverage on every input")
    return np.column_stack((time.values, ends))

def require_matching_monthly_support(source, sim, hist, ref):
    """Narrow guard: direct xclim mean/sum on calendar months, no change to other calibration routes."""
    if source.attrs.get("algorithm_id") != "temporal.xclim_statistics" or sim.attrs.get("statistic") not in {"mean", "sum"}:
        return
    # The execution-issued frequency handles even a one-month result. Detect
    # older complete monthly files too; dates alone never approve their support.
    frequency = sim.attrs.get("xclim_target_frequency")
    application = pd.DatetimeIndex(sim.time.values)
    legacy_monthly = (not frequency and len(application) > 1 and application.is_month_start.all()
                      and application.equals(pd.date_range(application[0], periods=len(application), freq="MS")))
    if not (_one_month(frequency) or legacy_monthly or sim.attrs.get("xclim_monthly_support") == _CONTRACT):
        return
    app_bounds, hist_bounds, ref_bounds = map(_one_period_per_selected_month, (sim, hist, ref))
    if "time_bounds" not in source or not np.array_equal(source.time_bounds.values, app_bounds):
        raise ValueError("Monthly xclim application bounds have not been preserved")
    def meaning(field):
        return tuple(field.attrs.get(name) for name in ("statistic", "temporal_semantics", "xclim_aggregate_time_basis"))
    if not meaning(sim)[-1] or meaning(hist) != meaning(sim) or meaning(ref) != meaning(sim):
        raise ValueError("Monthly xclim training and application need the same reducer, physical time meaning and clock")
    if not np.array_equal(hist_bounds, ref_bounds) or hist_bounds[-1, 1] > app_bounds[0, 0]:
        raise ValueError("Monthly xclim history needs matching prior intervals strictly before application")
    identity = source.attrs.get("source_id")
    observed = ref.attrs.get("xclim_aggregate_source_id")
    if (not identity or sim.attrs.get("xclim_aggregate_source_id") != identity
            or hist.attrs.get("xclim_aggregate_source_id") != identity or not observed or observed == identity):
        raise ValueError("Monthly xclim calibration needs earlier simulation of this source and a distinct independent reference source")
    if (hist.attrs.get("xclim_aggregate_resource_role") != "historical_simulation"
            or ref.attrs.get("xclim_aggregate_resource_role") != "training_reference"
            or str(ref.attrs.get("xclim_aggregate_resource_provenance", "")).casefold()
                not in {"measured", "observation", "observations", "station_observations"}):
        raise ValueError("Monthly xclim history requires declared simulation and independent measured reference roles")
