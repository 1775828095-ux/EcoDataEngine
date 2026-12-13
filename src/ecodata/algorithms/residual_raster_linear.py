"""New bracketed UTC queries from live independently observed residual rasters."""
import numpy as np
import pandas as pd


def checked_residual_linear(context, targets, *, allow_exact=False, route="linear"):
    from dataclasses import replace
    from .raster_linear_instant_scope import checked_scope, KEY
    from .raster_reconstruction_task import grid_edges

    if route not in {"linear","nearest"}:
        raise ValueError("Unknown UTC residual reconstruction route")
    source=context.sources[0]
    event=source.history[-1] if source.history else None
    if event is None or event.method!="fusion.residual":
        return None
    ds=source.dataset
    field=ds[context.variable]
    report=event.parameters
    if (report.get("background_parent_used") is not True or report.get("measured_observation_parent_used") is not True
            or report.get("observation_epochs")!=field.sizes.get("time") or ds.attrs.get("crs")!="EPSG:4326"
            or field.dims!=("time","lat","lon") or set(field.coords)!=set(field.dims)
            or not field.attrs.get("physical_variable") or not field.attrs.get("units")
            or any(key in field.attrs for key in ("recovery_mask","uncertainty_variable","ancillary_variables"))):
        raise ValueError(f"Residual raster {route} requires an actual independently measured ordered UTC grid sequence, not a singleton or unreviewed field")
    output=ds.copy(deep=False)
    for axis in ("lat","lon"):
        label=ds[axis].attrs.get("bounds") or ds[axis].encoding.get("bounds")
        if not label or label not in ds:
            raise ValueError(f"Residual raster {route} needs the actual original fixed cell footprint")
        bounds=ds[label]
        if "time" in bounds.dims:
            collapsed=bounds.isel(time=0,drop=True)
            if not np.all(bounds.transpose("time",...).values==collapsed.values[None]):
                raise ValueError(f"Residual raster {route} cannot move verified cell footprints across dates")
            output[label]=collapsed
        grid_edges(output,axis)
    if any(not isinstance(date,str) or len(date)<13 or ":" not in date for date in targets):
        raise ValueError(f"Residual raster {route} needs separate explicit actual date-time labels")
    clock=checked_scope(replace(context,parameters=dict(context.parameters,**{KEY:True})),targets,min_targets=1)
    native,desired=pd.DatetimeIndex(field.time.values),pd.DatetimeIndex(targets)
    exact=desired.equals(native)
    if route=="linear" and desired.isin(native).all() and not (allow_exact and exact):
        raise ValueError("No new residual-raster UTC requests; use exact selection for an existing subset")
    proof=dict(clock=clock,exact=exact,footprint=output,new_queries=int((~desired.isin(native)).sum()))
    if route=="nearest":
        original=native.to_numpy(dtype="datetime64[ns]").astype("int64")
        requested=desired.to_numpy(dtype="datetime64[ns]").astype("int64")
        right=np.searchsorted(original,requested,side="left")
        left=np.maximum(right-1,0)
        picks=np.where((requested-original[left])<=(original[right]-requested),left,right)
        proof.update(indices=picks,native_donors=native.to_numpy()[picks])
    return proof
