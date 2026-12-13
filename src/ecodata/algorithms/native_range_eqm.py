"""EQM after a declared daily gauge range, not a silent acceptance clip."""
import numpy as np

from . import native_preprocessed_ratio as station

A=station.RANGE
B="bias.xsdba_eqm"
KEY="_verified_native_declared_gauge_range_eqm"
TOKEN=object()


def _shape(row,rows,field):
    if row[field]!=B or len(row["parents"])!=1:
        return None
    a=rows.get(row["parents"][0])
    if a is None or a[field]!=A or len(a["parents"])!=1:
        return None
    root=rows.get(a["parents"][0])
    if (field=="operation" and (root is None or root[field]!="source")) or (field=="algorithm" and root is not None):
        return None
    return a


def public(graph,row):
    return _shape(row,{n["id"]:n for n in graph["nodes"]},"algorithm") is not None


def checked(rows,row):
    if not _shape(row,rows,"operation"):
        return None
    return station.internal(rows,{**row,"operation":station.RATIO})


def guard(context,sim):
    is_app=sim.attrs.get("physical_variable")=="precipitation_amount" and sim.attrs.get("units")=="mm/day"
    source=context.sources[0]
    projected=(source.dataset.attrs.get("algorithm_id")==A or any(event.method==A for event in source.history))
    if is_app and projected and context.parameters.get(KEY) is not TOKEN:
        raise ValueError("Declared physical gauge range EQM requires actual earlier same-range model replay and independent untouched measurements")


def ensure_range(context,field):
    if context.parameters.get(KEY) is not TOKEN:
        return
    lo,hi=field.attrs.get("confirmed_station_output_bounds",())
    if not np.isfinite(field).all() or ((field<lo)|(field>hi)).any():
        raise ValueError("EQM was outside the declared physical gauge range; did not silently clip the adjusted result")
