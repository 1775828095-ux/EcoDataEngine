"""A narrow retained-observation continuation of an actual station-grid result."""
import numpy as np
import xarray as xr

from .station_grid_fusion import _daily, canonical_daily_bounds, check_daily_station_parent, declared_utc_day
from .station_series import _same_station, _station_location, station_target_from_dataset

SCOPE = "_checked_station_fallback"


def check_pair(context):
    """The support is a separate original gauge at the exact same station/day."""
    i = context.parameters.get("primary_index")
    proof = context.parameters[SCOPE]
    if type(i) is not int or i != proof["primary_index"]:
        raise ValueError("Keep the actual station-grid product as primary when applying a measured fallback")
    if not proof["support_is_raw"]:
        raise ValueError("The fallback requires an independent original measured file, not a processed estimate")
    v = context.variable
    primary = canonical_daily_bounds(context.sources[i].dataset)
    support = check_daily_station_parent(context.sources[1-i].dataset, v)
    _daily(primary, v)
    declared_utc_day(primary, v)
    source_ids = {primary.attrs.get(k) for k in ("source_id", "point_source_id", "grid_source_id")}
    member = support.attrs.get("workflow_member_token")
    if (not support.attrs.get("source_id") or support.attrs["source_id"] in source_ids
            or not member or not primary.attrs.get("workflow_member_token")
            or member == primary.attrs["workflow_member_token"]):
        raise ValueError("Fallback needs an independent original measured source and source member")
    if support.attrs.get("ecodata_resource_for") not in (None, primary.attrs.get("point_source_id")):
        raise ValueError("Fallback file is explicitly bound to a different original station source")
    _same_station(_station_location(primary, v), station_target_from_dataset(support, v))
    a, b = primary[v], support[v]
    try:
        xr.align(a, b, join="exact", copy=False)
    except ValueError as e:
        raise ValueError("Fallback gauge needs the exact same station grid and daily labels") from e
    if (not np.array_equal(primary.time_bounds, support.time_bounds) or
            any(a.attrs.get(key) != b.attrs.get(key) for key in (
                "units", "physical_variable", "physical_definition", "spatial_semantics", "temporal_semantics"))):
        raise ValueError("Fallback gauge and actual station product must have identical physical units, quantity and daily intervals")
    name = a.attrs.get("recovery_mask")
    mask = primary.get(name) if name else None
    if (mask is None or mask.dims != a.dims or mask.dtype.kind not in "bui"
            or not np.isin(mask.values, [0, 1]).all()
            or (mask.astype(bool) & a.isnull()).any()):
        raise ValueError("Actual station-grid parent needs its checked estimate recovery mask")
    if v+"__fallback_observed" in primary:
        raise ValueError("Primary already has fallback provenance; do not overwrite it")
    return primary, support


def apply_measured_fallback(context, primary, support):
    """Write only actual empty cells and keep old modeled vs new measured origins distinct."""
    v = context.variable
    a, b = primary[v], support[v]
    matches = a.isnull() & b.notnull()
    if not bool(matches.any()):
        raise ValueError("The independent measured source has no valid value for an actual remaining gap")
    out = primary.copy(deep=True)
    out[v] = xr.where(matches, b, a).assign_attrs(a.attrs)
    mask = v+"__fallback_observed"
    out[mask] = matches.astype("uint8").assign_attrs(
        long_name="Gap filled from independent original measured source", source_id=support.attrs["source_id"])
    out[v].attrs["independent_observation_fallback_mask"] = mask
    return out, dict(filled=int(matches.sum()), retained_values_unchanged=True,
                     primary_index=context.parameters["primary_index"],
                     independent_measured_fallback=True, fallback_source_id=support.attrs["source_id"],
                     old_grid_estimate_mask_kept=True, new_observed_fallback_mask=mask)
