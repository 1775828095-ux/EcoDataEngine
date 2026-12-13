"""Explicit nearest-donor radius on a single original hourly UTC measured series."""
import numpy as np

from .dag import DAGError
from .native_nearest_edk import _identity
from .native_preprocessed_ratio import _held
from .raster_reconstruction_task import _utc_declared
from .station_series import _hourly_definition, _regular_times, _station_location

RADIUS="nearest_max_donor_hours"


def original(context):
    radius=context.parameters.get(RADIUS)
    if type(radius) is not int or not 1<=radius<=24 or len(context.sources)!=1:
        raise DAGError("A bounded nearest radius must be explicitly declared as 1–24 hours")
    bundle,=context.sources
    source=bundle.dataset
    f=source.get(context.variable)
    if (bundle.history or f is None or f.dims!=("time",) or f.dtype.kind not in "fiu"
            or f.size>2_000_000 or np.isinf(f).any() or not _identity(source)
            or source.attrs.get("source_role") not in {"measured","observation","original_measurement"}
            or f.attrs.get("source_role",source.attrs.get("source_role")) not in
                {"measured","observation","original_measurement"}
            or f.attrs.get("spatial_semantics")!="point"
            or _held(source,f) or not _utc_declared(source,f)
            or context.parameters.get("raster_successor_target_timestamps")):
        raise DAGError("Bounded nearest requires an original unprotected measured single-station UTC hourly series")
    _station_location(source,context.variable)
    times=_regular_times(source,f,np.timedelta64(1,"h"))
    _hourly_definition(source,f,times)
    values = np.asarray(f.values, dtype=float)
    if np.count_nonzero(np.isfinite(values)) < 2:
        raise DAGError("Bounded nearest needs at least two finite retained hourly donors")
    return values, radius


def restrict(original_values, candidate, radius):
    observed=np.flatnonzero(np.isfinite(original_values))
    missing=np.flatnonzero(np.isnan(original_values))
    positions=np.searchsorted(observed,missing)
    left=observed[np.maximum(0,positions-1)]
    right=observed[np.minimum(len(observed)-1,positions)]
    distance=np.minimum(abs(left-missing),abs(right-missing))
    keep=missing[distance<=radius]
    out=original_values.copy()
    out[keep]=candidate[keep]
    return out,dict(nearest_max_donor_hours=radius,retained_outside_donor_radius=int(len(missing)-len(keep)),
                    eligible_actual_donor_gaps=int(len(keep)),used_application_for_history_fit=False)
