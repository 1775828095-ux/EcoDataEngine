"""Temporal nearest for a genuine inverse-variance raster product.

An unchanged interval retains its uncertainty. At a new instant, the old
sigma describes only the selected donor, not temporal prediction error.
"""
import numpy as np
import pandas as pd

from .raster_reconstruction_task import _utc_declared
from ecodata.fusion.weighted import support_names


def native_weighted_nearest(context, targets, bounded):
    bundle = context.sources[0]
    source = bundle.dataset
    if not bundle.history or bundle.history[-1].method != "fusion.uncertainty_weighted":
        return None
    record = bundle.history[-1].parameters
    cname = record.get("direct_weighted_uncertainty_variable")
    contributors = record.get("direct_weighted_source_identities", ())
    if (not cname or source.attrs.get("fusion_method") != "inverse_variance"
            or len(set(contributors)) < 2):
        return None
    field = source[context.variable]
    sigma = source.get(cname)
    if (sigma is None or sigma.dims != field.dims or sigma.attrs.get("units") != field.attrs.get("units")
            or sigma.attrs.get("uncertainty_kind") != "standard_deviation"
            or sigma.attrs.get("uncertainty_for_variable", context.variable) != context.variable
            or not _utc_declared(source, field)):
        raise ValueError("Weighted raster nearest needs actual UTC and matching source standard deviations")
    if not bool(np.isfinite(field).all() & (np.isfinite(sigma) & (sigma > 0)).all()):
        raise ValueError("Weighted raster nearest needs a finite field and positive original donor deviations")
    exact = bounded(source, context.variable, targets)
    coords = {k for k in support_names(field) if k in source and "time" not in source[k].dims}
    if exact is not None:
        exact = exact.assign({k: source[k] for k in coords})
        exact[cname] = sigma.sel(time=exact.time)
        return exact, dict(preserved_original_intervals=True, temporal_interpolation_executed=False,
                           selected_labels=exact.sizes['time'], exact_original_uncertainty=True)

    meaning = field.attrs.get("temporal_semantics", source.attrs.get("temporal_semantics"))
    if (meaning != "instantaneous" or field.time.dtype.kind != "M"
            or field.time.attrs.get("bounds") or field.time.encoding.get("bounds") or "time_bounds" in source):
        raise ValueError("Weighted raster nearest at new dates requires actual UTC instants, not interval values")
    original, target = pd.DatetimeIndex(field.time.values), pd.DatetimeIndex(targets)
    if (len(original) < 2 or original.hasnans or target.hasnans or original.tz is not None or target.tz is not None
            or not original.is_unique or not target.is_unique or not original.is_monotonic_increasing
            or not target.is_monotonic_increasing or not len(target) or target[0] < original[0]
            or target[-1] > original[-1] or len(set(np.diff(original.asi8))) != 1):
        raise ValueError("Weighted raster nearest needs finite ordered UTC queries bracketed by regular native donors")

    # Index the same original donor for both the value and its own sigma.
    # In a tie use the earlier donor, which agrees with the existing pandas
    # nearest interpolator. Do not attach sigma for the new time as if measured.
    hi = np.searchsorted(original.asi8, target.asi8).clip(1, len(original)-1)
    lo = hi-1
    at = np.where(target.asi8-original.asi8[lo] <= original.asi8[hi]-target.asi8, lo, hi)
    exact_labels = np.array_equal(original.asi8[at], target.asi8)
    out = source[[context.variable, cname, *sorted(coords)]].isel(time=at)
    if exact_labels:
        return out, dict(exact_original_uncertainty=True, temporal_interpolation_executed=False,
                         selected_labels=out.sizes['time'])
    donor = out.time.values.copy()
    out = out.assign_coords(time=target).rename({cname: "temporal_nearest_donor_standard_deviation"})
    out.time.attrs.update(timezone="UTC", time_basis="UTC")
    out["temporal_nearest_donor_time"] = ("time", donor, {"time_basis": "UTC"})
    out["temporal_nearest_donor_standard_deviation"].attrs = {
        "units": field.attrs["units"], "applies_to": "temporal_nearest_donor_time",
        "meaning": "selected donor standard deviation only; excludes temporal prediction error",
    }
    out[context.variable].attrs.update(source_role="model_estimate")
    out.attrs.update(source_role="model_estimate", temporal_uncertainty="unverified_at_new_targets")
    return out, dict(temporal_interpolation_executed=True, extrapolation="forbidden", original_donor_only_uncertainty=True)
