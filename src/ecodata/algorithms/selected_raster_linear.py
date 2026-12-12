"""Distinct bracketed raster-linear queries after an actual exact raw subset."""
import numpy as np
import pandas as pd

from .raster_linear_baseline_successor import maintain_footprint


def instant_selected_scope(context, targets, *, allow_exact=False, route="linear"):
    from .raster_reconstruction_task import grid_edges
    from .raster_linear_instant_scope import checked_scope, KEY
    from dataclasses import replace

    bundle = context.sources[0]
    event = bundle.history[-1] if bundle.history else None
    if (event is None or event.method != "bridge.select_time"
            or event.parameters.get("interpolated") is not False
            or event.parameters.get("method") != "exact labelled subset"):
        return None
    if route not in {"linear","nearest"}:
        raise ValueError("Unknown actual post-selection temporal method")
    source = bundle.dataset
    field = source[context.variable]
    if route=="nearest" and source.attrs.get("source_role") not in {"model_estimate","forecast","simulation"}:
        raise ValueError("Raster nearest after an exact selection needs an identified original modeled instantaneous grid")
    if (field.dims != ("time","lat","lon") or set(field.coords) != set(field.dims) or source.attrs.get("crs") != "EPSG:4326"
            or not field.attrs.get("physical_variable") or not field.attrs.get("units")
            or event.parameters.get("selected_steps") != field.sizes["time"]):
        raise ValueError(f"Raster {route} after exact selection needs an actual physical native UTC grid")
    if any(not isinstance(value, str) or len(value)<13 or ":" not in value for value in targets):
        raise ValueError(f"Raster {route} after exact selection needs explicit separate UTC date-time labels")
    footprint = {context.variable}
    for axis in ("lat","lon"):
        key = source[axis].attrs.get("bounds") or source[axis].encoding.get("bounds")
        if not key or key not in source:
            raise ValueError(f"Raster {route} after exact selection must retain the original defined cell footprint")
        grid_edges(source,axis)
        footprint.add(key)
    # Conservative scope: no unreviewed data variables or ancillary pointers
    # from the old time axis become provenance for a new numerical estimate.
    if any(name not in footprint and name != "time_bounds" for name in source.data_vars) or any(
            key in field.attrs for key in ("recovery_mask","ancillary_variables","uncertainty_variable")):
        raise ValueError(f"Raster {route} after exact selection cannot discard or relabel existing time-local ancillary evidence")
    time_attrs = checked_scope(replace(context,parameters=dict(context.parameters,**{KEY:True})),targets,min_targets=1)
    native, desired = pd.DatetimeIndex(field.time.values), pd.DatetimeIndex(targets)
    exact = desired.equals(native)
    if route=="linear" and desired.isin(native).all() and not (allow_exact and exact):
        raise ValueError("No new raster-linear instants; use exact time selection for a strict existing subset")
    proof=dict(clock=time_attrs,exact=exact,new=int((~desired.isin(native)).sum()))
    if route=="nearest":
        n=native.as_unit("ns").asi8
        q=desired.as_unit("ns").asi8
        right=n.searchsorted(q,side="left")
        left=np.maximum(right-1,0)
        picks=np.where(q-n[left]<=n[right]-q,left,right)
        proof.update(indices=picks,original_donor_utc=native.values[picks])
    return proof


def retain_selected_footprint(source, out, variable):
    out = maintain_footprint(source, out)
    for attrs in (out.attrs,out[variable].attrs):
        attrs.update(source_role="model_estimate",ecodata_resource_provenance="model_estimate")
    return out
