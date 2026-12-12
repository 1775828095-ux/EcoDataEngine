"""A scope-checked live MetPy pressure layer may supply original time anchors."""
from dataclasses import replace
import numpy as np
import pandas as pd

from .pressure_plane import _pressure_axes, _verified_values, _SCALES
from .raster_reconstruction_task import _utc_declared
from ecodata.core.exceptions import SchemaError

PROTECTED={"test","holdout","final_test","validation","independent_validation","acceptance","truth","evaluation"}


def _one_pressure(field):
    axes = _pressure_axes(field)
    if len(axes) != 1 or "z" in field.coords:
        raise ValueError("Visible-pressure transfer needs one labelled actual pressure per source")
    axis, = axes
    try:
        values = _verified_values(axis)
    except SchemaError as exc:
        raise ValueError(str(exc)) from exc
    if values.size != 1:
        raise ValueError("Visible-pressure transfer needs exactly one explicit pressure on each source")
    return axis,float(values.item())


def _rectilinear(dataset,axis):
    values=dataset.get(axis)
    if (values is None or values.dims!=(axis,) or values.size<2
            or values.dtype.kind not in "fiu" or not np.isfinite(values.values).all()
            or not (np.diff(values.values)>0).all()
            or np.max(np.abs(values.values)) > (90 if axis=="lat" else 180)):
        raise ValueError("Visible-pressure transfer needs real ordered geographic grid centres")
    return values.values


def checked_visible_pressure(context):
    i=context.parameters.get("fine_index")
    if len(context.sources)!=2 or i not in (0,1):
        return context,None
    fine=context.sources[i]; ds=fine.dataset
    if ds.attrs.get("algorithm_id")!="vertical.metpy":
        return context,None
    peer=context.sources[1-i]; cs=peer.dataset; v=context.variable
    left,right=ds[v],cs[v]
    p,lvl=_one_pressure(left); q,peer_lvl=_one_pressure(right)
    if (left.dims!=("time",p.name,"lat","lon") or p.dims!=(p.name,)
            or right.dims!=("time","lat","lon") or q.dims!=()):
        raise ValueError("Visible-pressure transfer needs one actual MetPy-selected pressure and one native single-pressure peer")
    receipt=fine.history[-1] if fine.history else None
    if (receipt is None or receipt.method!="vertical.metpy" or receipt.parameters.get("vertical_coordinate")!=p.name
            or receipt.parameters.get("output_unit")!=p.attrs["units"] or receipt.parameters.get("target_levels")!=[lvl]):
        raise ValueError("Visible-pressure transfer needs the actual local MetPy execution receipt")
    if not np.isclose(lvl*_SCALES[p.attrs["units"]],peer_lvl*_SCALES[q.attrs["units"]],rtol=1e-11,atol=1e-6):
        raise ValueError("Visible-pressure transfer needs an independent peer at the same actual pressure")
    identities = [str(a.attrs.get("source_id") or "").strip().casefold() for a in (ds,cs)]
    if (not all(identities) or len(set(identities))!=2 or any(src.attrs.get("crs")!="EPSG:4326" for src in (ds,cs))
            or not left.attrs.get("units") or left.attrs.get("units")!=right.attrs.get("units")
            or not left.attrs.get("physical_variable") or left.attrs.get("physical_variable")!=right.attrs.get("physical_variable")
            or not left.attrs.get("physical_definition") or left.attrs.get("physical_definition")!=right.attrs.get("physical_definition")):
        raise ValueError("Visible-pressure transfer needs independent geographic sources with the same physical variable and units")
    if any(str(meta.get(k,"")).strip().casefold() in PROTECTED for meta in (ds.attrs,cs.attrs,left.attrs,right.attrs)
            for k in ("split","source_role","data_role","validation_role")):
        raise ValueError("Protected scoring fields cannot act as visible pressure-transfer anchors")
    dates=pd.DatetimeIndex(context.parameters.get("raster_target_times",[]))
    if not len(dates) or dates.tz is not None or dates.hasnans or not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("Visible-pressure transfer needs explicit ordered requested UTC labels")
    clocks=[]
    for src,field in ((ds,left),(cs,right)):
        t=pd.DatetimeIndex(src.time.values)
        if (src.time.dims!=("time",) or src.time.dtype.kind!="M" or len(t)<2 or t.hasnans
                or not t.is_unique or not t.is_monotonic_increasing or not _utc_declared(src,field)
                or field.attrs.get("temporal_semantics")!="instantaneous" or "time_bounds" in src
                or src.time.attrs.get("bounds") or src.time.encoding.get("bounds")
                or field.size>2_000_000 or not np.isfinite(field).all() or dates[0]<t[0] or dates[-1]>t[-1]):
            raise ValueError("Visible-pressure transfer needs actual UTC instantaneous support for each requested date")
        clocks.append(t)
    if clocks[0][0]<clocks[1][0] or clocks[0][-1]>clocks[1][-1]:
        raise ValueError("Visible-pressure transfer coarse dates must bracket original fine anchors too")
    sizes=[]
    for axis,axis_query in (("lat",context.target_lat),("lon",context.target_lon)):
        fine_vals,other_vals=_rectilinear(ds,axis),_rectilinear(cs,axis)
        targets=np.asarray(axis_query,dtype=float)
        if (targets.ndim!=1 or not targets.size or not np.isfinite(targets).all() or not (np.diff(targets)>0).all()
                or fine_vals[0]<other_vals[0] or fine_vals[-1]>other_vals[-1]
                or targets[0]<fine_vals[0] or targets[-1]>fine_vals[-1]):
            raise ValueError("Visible-pressure transfer must stay inside its actual spatial footprint")
        sizes.append(max(len(targets),len(fine_vals)))
    if len(dates.union(clocks[0]))*sizes[0]*sizes[1]>2_000_000:
        raise ValueError("Visible-pressure transfer exceeds the reviewed small-grid bound")
    plane=ds.isel({p.name:0},drop=False)
    pressure=plane[p.name]
    sources=list(context.sources)
    sources[i]=replace(fine,dataset=plane.drop_vars(p.name))
    sources[1-i]=replace(peer,dataset=cs.drop_vars(q.name))
    return replace(context,sources=tuple(sources)),pressure
