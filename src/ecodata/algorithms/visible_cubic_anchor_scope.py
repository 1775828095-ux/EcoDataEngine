"""The precise live cubic-fine instantaneous residual route, not other scopes."""
import numpy as np
import pandas as pd


def check_actual_cubic_fine_clock(context, fine_index, targets):
    from .raster_reconstruction_task import _utc_declared

    fine,coarse=(context.sources[j] for j in (fine_index,1-fine_index))
    if (not fine.history or fine.history[-1].method!="reconstruction.grid_gap_cubic"
            or not fine.history[-1].parameters.get("visible_values_preserved")
            or fine.history[-1].parameters.get("analytic_identity")):
        return
    ds=(fine.dataset,coarse.dataset)
    field=[record[context.variable] for record in ds]
    if field[0].attrs.get("temporal_semantics",ds[0].attrs.get("temporal_semantics"))!="instantaneous":
        return  # Other supported interval or pressure routes keep their existing validators.
    ids=[record.attrs.get("source_id") for record in ds]
    if (any(not isinstance(v,str) or not v.strip() for v in ids)
            or ids[0].strip().casefold()==ids[1].strip().casefold()):
        raise ValueError("Cubic fine residual requires independently identified fine and coarse sources")
    for name in ("physical_variable","units"):
        if not field[0].attrs.get(name) or field[0].attrs[name]!=field[1].attrs.get(name):
            raise ValueError("Cubic fine residual needs the same actual physical quantity and native unit on both branches")
    wanted=pd.DatetimeIndex(targets)
    if wanted.hasnans or wanted.tz is not None or not len(wanted) or not wanted.is_unique or not wanted.is_monotonic_increasing:
        raise ValueError("Cubic fine residual needs explicitly ordered and unique requested UTC instants")
    clocks=[]
    for d,a in zip(ds,field):
        clock=a.time
        semantics=a.attrs.get("temporal_semantics",d.attrs.get("temporal_semantics"))
        if (semantics!="instantaneous" or clock.dtype.kind!="M" or not _utc_declared(d,a)
                or "time_bounds" in d or clock.attrs.get("bounds") or clock.encoding.get("bounds")):
            raise ValueError("Cubic fine residual requires actual UTC instantaneous fine and coarse clocks, not interval statistics")
        t=pd.DatetimeIndex(clock.values)
        if (len(t)<2 or t.hasnans or not t.is_unique or not t.is_monotonic_increasing or not np.isfinite(a.values).all()):
            raise ValueError("Cubic fine residual requires finite distinct original UTC instants on both branches")
        if wanted[0]<t[0] or wanted[-1]>t[-1]:
            raise ValueError("Cubic fine residual target instants must be bracketed by both actual UTC branches")
        clocks.append(t)
    if clocks[0][0]<clocks[1][0] or clocks[0][-1]>clocks[1][-1]:
        raise ValueError("Cubic fine anchors must be bracketed by the true independent coarse time support")
