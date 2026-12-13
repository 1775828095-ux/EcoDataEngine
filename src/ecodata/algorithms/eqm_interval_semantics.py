"""Aggregate only whole native hourly Kelvin intervals after an actual prior EQM fit."""
import numpy as np
import pandas as pd

from ecodata.core.exceptions import SchemaError
from ecodata.temporal.semantic import _validated_bounds, normalize_frequency
from .raster_reconstruction_task import _utc_declared


def verified_earlier_eqm_hourly_windows(context):
    if len(context.sources) != 1:
        return {}
    bundle = context.sources[0]
    ds = bundle.dataset
    record = bundle.history[-1] if bundle.history else None
    field = ds.get(context.variable)
    if (record is None or record.method != "bias.xsdba_eqm" or field is None
            or field.dims != ("time", "lat", "lon")
            or ds.attrs.get("bias_adjustment_applied") != record.method
            or ds.attrs.get("source_role") not in {"model", "model_estimate", "simulation", "forecast"}
            or field.attrs.get("physical_variable") != "air_temperature" or field.attrs.get("units") != "K"
            or field.attrs.get("temporal_semantics") not in {"interval_mean", "mean"}
            or not context.parameters.get("target_time_frequency")):
        return {}
    if (not _utc_declared(ds, field) or field.time.dtype.kind != "M"
            or not (field.time.attrs.get("bounds") or field.time.encoding.get("bounds"))):
        raise SchemaError("Native hourly EQM means need verified UTC interval bounds before aggregation")
    edges = _validated_bounds(ds)
    one_hour = np.timedelta64(1, "h")
    exact_hour = (edges.size and np.all(edges[:, 1]-edges[:, 0] == one_hour)
                  and np.array_equal(edges[:-1, 1], edges[1:, 0])
                  and (np.array_equal(field.time.values, edges[:, 0]) or np.array_equal(field.time.values, edges[:, 1])))
    if not exact_hour:
        # Narrow to actual native whole-hour model means, not a broader change
        # to fitting conventions or software's existing calendar statistics.
        return {}
    actual_start = pd.Timestamp(edges[0, 0])
    try:
        fit_end = pd.Timestamp(record.parameters["training_end"])
    except (KeyError, ValueError, TypeError) as exc:
        raise SchemaError("Hourly EQM fit lacks an executed earlier training window") from exc
    if (pd.isna(fit_end) or fit_end.tz is not None
            or fit_end + pd.Timedelta(hours=1) > actual_start):
        raise SchemaError("Hourly EQM training must end strictly before the original application UTC intervals")
    freq = normalize_frequency(context.parameters["target_time_frequency"])
    start, end = pd.Timestamp(edges[0, 0]), pd.Timestamp(edges[-1, 1])
    offset = pd.tseries.frequencies.to_offset(freq)
    if start + offset < start + pd.Timedelta(hours=1):
        raise SchemaError("Do not subdivide hourly EQM interval means into unobserved subinterval means")
    target = pd.date_range(start, end, freq=offset)
    real = pd.DatetimeIndex(np.r_[edges[0, 0], edges[:, 1]])
    if not target.isin(real).all():
        raise SchemaError("Output EQM interval bounds must be actual original UTC edges, not subdivisions")
    return dict(whole_native_hourly_eqm_windows_verified=True, earlier_live_eqm_phase_verified=True)
