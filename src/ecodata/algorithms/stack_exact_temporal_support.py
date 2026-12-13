"""A shared nominal date is not a shared observation window for feature stacks."""
import numpy as np
import xarray as xr

from ecodata.core.exceptions import SchemaError
from .raster_reconstruction_task import _utc_declared
from .unchanged_time_support import _matches_time_coordinate

INTERVALS=frozenset({"mean","interval_mean","accumulation","interval_total","total","total_accumulated"})


def shared_actual_bounds(datasets):
    fields=[(ds,v,v.attrs.get("temporal_semantics",ds.attrs.get("temporal_semantics")))
            for ds in datasets for v in ds.data_vars.values() if {"lat","lon"}<=set(v.dims)]
    if not any(semantic in INTERVALS for _,_,semantic in fields):
        return None  # Existing purely instantaneous/static stack behavior.
    common=None
    for ds,v,semantic in fields:
        if "time" not in v.coords and semantic=="static":
            continue  # Explicitly static feature, not guessed from a missing clock.
        if semantic not in INTERVALS:
            raise SchemaError("Stacked interval features cannot compare instantaneous or unknown support as identical actual UTC intervals")
        t=v.coords.get("time")
        if (t is None or t.ndim or t.dtype.kind!="M" or np.isnat(t.values)
                or not _utc_declared(ds,v)):
            raise SchemaError("Stacked interval features require their explicit actual UTC intervals and one original label")
        name=t.attrs.get("bounds") or t.encoding.get("bounds")
        b=ds.get(name)
        if (not name or b is None or not _matches_time_coordinate(t,b)
                or b.dims[0] in {"time","lat","lon","feature"} or np.isnat(b.values).any()):
            raise SchemaError("Stacked interval features require their actual UTC intervals; bounds cannot be inferred")
        if common is None:
            common=(t.values,b.values)
        elif not (np.array_equal(t.values,common[0]) and np.array_equal(b.values,common[1])):
            raise SchemaError("Stacked interval features require identical actual UTC intervals, not merely matching labels")
    return common


def retain_actual_bounds(output, support):
    t,b=support
    time=xr.DataArray(t,attrs=dict(time_basis="UTC",timezone="UTC",bounds="time_bounds"))
    output=output.assign_coords(time=time)
    output["time_bounds"]=(("bounds",),b,{"long_name":"Actual common source time interval endpoints"})
    return output
