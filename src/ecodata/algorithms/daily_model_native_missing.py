"""Bounded separation of missing whole UTC days from same-day spatial gaps."""
import numpy as np

from ecodata.algorithms.station_series import _daily_units, _nearest, _not_protected, _regular_times
from ecodata.core.exceptions import SchemaError
from ecodata.engines.units import normalize_unit


def checked_whole_missing_day(source, variable, target, *, allow_spatial_holes):
    """Verify one internal day's genuinely unknown model support, never observations."""
    field = source.get(variable)
    if not isinstance(target, dict) or field is None or field.dims != ("time", "lat", "lon"):
        return None
    if (field.dtype.kind != "f" or field.size > 2_000_000
            or min(field.sizes["lat"], field.sizes["lon"]) < 2 or field.sizes["lat"]*field.sizes["lon"] > 4096
            or field.attrs.get("physical_variable") != "precipitation_amount"
            or field.attrs.get("temporal_semantics") not in {"accumulation", "interval_total"}
            or field.attrs.get("spatial_semantics") not in {"grid_estimate", "cell_mean"}
            or normalize_unit(field.attrs.get("units")) != "mm"):
        return None
    mask = np.isnan(field.values)
    whole = mask.all(axis=(1, 2))
    if not whole.any():
        return None
    _not_protected(source,field)
    model_roles = {"simulation", "model_estimate", "forecast"}
    role = source.attrs.get("source_role")
    if (source.attrs.get("crs") != "EPSG:4326" or role not in model_roles
            or field.attrs.get("source_role",role) not in model_roles or not source.attrs.get("source_id")
            or not target.get("source_id") or target["source_id"] == source.attrs["source_id"]
            or field.attrs.get("recovery_mask") or "grid_gap_recovered" in source
            or any(source.attrs.get(x) for x in ("bias_adjustment_applied","calibration_signature","fusion_method"))):
        raise SchemaError("A whole missing day can only be retained on original WGS84 model rainfall with independent station geometry")
    if (whole.sum() != 1 or whole[0] or whole[-1] or np.isinf(field.values).any()
            or np.any(field.values[np.isfinite(field.values)]<0)):
        raise SchemaError("Whole-day staging is restricted to one actual bounded interior date in nonnegative model rainfall")
    times = _regular_times(source,field,np.timedelta64(1,"D"))
    _daily_units(source,field,field.attrs["units"],times)
    _nearest(field,source,target,("lat","lon"))
    subset = source.isel(time=np.flatnonzero(~whole))
    holes = mask[~whole]
    if allow_spatial_holes:
        from ecodata.algorithms.raster_gap_prediction import isolated_interior_grid_gaps
        diagonal = holes[:,:-2,:-2] | holes[:,:-2,2:] | holes[:,2:,:-2] | holes[:,2:,2:]
        zones = np.floor((source.lon.values + 180.)/6.).astype(int) + 1
        ymin, ymax = source.lat.min().item(), source.lat.max().item()
        if (not isolated_interior_grid_gaps(subset,variable) or np.any(holes[:,1:-1,1:-1] & diagonal)
                or np.count_nonzero(holes.any(axis=(1,2))) > 64 or np.unique(zones).size != 1
                or not 1 <= zones[0] <= 60 or ymin < -80 or ymax > 84 or ymin < 0 < ymax):
            raise SchemaError("Two-stage daily rainfall needs only sparse isolated interior same-day cells with real neighbors")
    elif holes.any():
        raise SchemaError("Exact daily selection may retain one entirely missing model day, not partially missing cells")
    return whole
