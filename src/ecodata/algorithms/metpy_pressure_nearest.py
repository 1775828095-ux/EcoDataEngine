"""An exact original-time subset of an actually executed single physical MetPy pressure."""
from dataclasses import replace
import numpy as np
import pandas as pd

from ecodata.core.exceptions import SchemaError
from .pressure_plane import _pressure_axes, _verified_values
from .raster_reconstruction_task import _utc_declared
from .station_series import _not_protected

INTERVALS={"interval_mean","mean","interval_total","accumulation"}
INSTANTS={"instantaneous","instant","point_in_time"}


def native_metpy_pressure_time(context):
    if len(context.sources)!=1:
        return context,None
    src,=context.sources; ds=src.dataset
    if ds.attrs.get("algorithm_id")!="vertical.metpy" or context.variable not in ds:
        return context,None
    field=ds[context.variable]; axes=_pressure_axes(field)
    if len(axes)!=1 or "z" in field.coords:
        raise ValueError("Exact pressure nearest needs one explicit real pressure axis")
    p,=axes
    try:
        vals=_verified_values(p)
    except SchemaError as exc:
        raise ValueError(str(exc)) from exc
    if vals.size!=1 or p.dims!=(p.name,) or field.dims!=("time",p.name,"lat","lon"):
        raise ValueError("Exact pressure nearest needs one actually selected MetPy pressure, not an unselected volume")
    if (not src.history or src.history[-1].method!="vertical.metpy"
            or src.history[-1].parameters.get("vertical_coordinate")!=p.name
            or src.history[-1].parameters.get("output_unit")!=p.attrs["units"]
            or src.history[-1].parameters.get("target_levels")!=[float(vals.item())]):
        raise ValueError("Exact pressure nearest needs the actual local MetPy execution receipt")
    _not_protected(ds,field)
    if (ds.time.dtype.kind!="M" or not _utc_declared(ds,field) or field.size>2_000_000
            or ds.time.dims!=("time",)):
        raise ValueError("Exact pressure nearest needs native ordered true UTC records on the reviewed grid")
    clock=pd.DatetimeIndex(ds.time.values)
    requested=pd.DatetimeIndex(context.parameters.get("raster_target_times",[]))
    if (len(clock)<2 or clock.hasnans or not clock.is_unique or not clock.is_monotonic_increasing
            or not len(requested) or requested.tz is not None or requested.hasnans or not requested.is_unique
            or not requested.is_monotonic_increasing):
        raise ValueError("Exact pressure nearest needs native ordered true UTC records on the reviewed grid")
    indices=clock.get_indexer(requested)
    if (indices<0).any():
        raise ValueError("Exact pressure nearest can only select originally present UTC labels, not new estimates at different times")
    semantics=field.attrs.get("temporal_semantics",ds.attrs.get("temporal_semantics"))
    if (semantics not in INTERVALS|INSTANTS or (semantics in INSTANTS and
            ("time_bounds" in ds or ds.time.attrs.get("bounds") or ds.time.encoding.get("bounds")))):
        raise ValueError("Exact pressure nearest needs verified instants or bounded intervals, not an ambiguous clock")
    plane=ds.isel({p.name:0},drop=False)
    if not np.isfinite(plane[context.variable].isel(time=indices)).all():
        raise ValueError("Exact pressure nearest cannot fill an unknown selected cell with a different time's sample")
    return replace(context,sources=(replace(src,dataset=plane),)),(
        dict(retained_actual_pressure=float(vals.item()),pressure_unit=p.attrs["units"],
          temporal_interpolation_executed=False,selected_labels=len(indices),preserved_original_intervals=semantics in INTERVALS),
        indices)
