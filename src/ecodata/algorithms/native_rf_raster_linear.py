"""Interpolate independently fitted native RF instants, never pad their endpoints."""
import numpy as np
import pandas as pd


def checked(context, targets):
    from .station_rf_visible_epochs import A, BACKGROUND, _verified_fitted_series, _axes, same_temporal_grid

    bundle,=context.sources
    last=bundle.history[-1] if bundle.history else None
    if not last or last.method not in (A,BACKGROUND):
        return None
    matched=_verified_fitted_series(context)
    if matched is None:
        return None
    data,field,native=matched
    wanted=pd.DatetimeIndex(targets)
    if (not isinstance(targets,(list,tuple)) or not len(wanted) or len(wanted)>96
            or any(not isinstance(t,str) or len(t)<16 or ":" not in t for t in targets)
            or wanted.tz is not None or wanted.hasnans or not wanted.is_unique or not wanted.is_monotonic_increasing
            or wanted[0]<native[0] or wanted[-1]>native[-1]
            or any(context.parameters.get(k) is not None for k in ("target_time_frequency","target_times"))
            or not same_temporal_grid(context,data)):
        raise ValueError("Live RF raster linear requires sorted truly bracketed UTC queries on its identical original model grid")
    _axes(data,declared=True)
    return data,field,native,wanted


def interpolate(context,proof,spec,started):
    from .open_source_spatial import finish
    from .raster_temporal import time_field

    source,field,native,wanted=proof
    out=time_field(field,wanted,"linear").to_dataset()
    if not np.isfinite(out[context.variable]).all():
        raise ValueError("Verified RF raster linear generated a nonfinite result")
    for axis in ("lat","lon"):
        name=source[axis].attrs.get("bounds") or source[axis].encoding.get("bounds")
        out[name]=source[name].variable
        out[axis].attrs["bounds"]=name
    out.time.attrs.update(time_basis="UTC",timezone="UTC")
    right=native.searchsorted(wanted)
    left=np.where(native.take(right)==wanted,right,right-1)
    for name,k in (("left",left),("right",right)):
        out[f"native_rf_linear_{name}_UTC"]=("time",native.take(k).values,{"time_basis":"UTC"})
    return finish(context,spec,out,dict(method="linear",reference_used=False,temporal_extrapolation=False,
                  actual_native_rf_source=context.sources[0].history[-1].method,
                  original_independently_fitted_epochs=len(native)),started)
