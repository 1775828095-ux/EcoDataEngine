"""Exact Cressman centres and prior-only CalendarKNN at one genuinely surveyed site."""
from dataclasses import replace

import numpy as np
import pandas as pd

from ecodata.core.exceptions import SchemaError
from ecodata.core.schemas import EcoDataBundle
from .native_nearest_edk import _identity,_protected
from .native_metpy_daily import CRESSMAN
from .station_live_drift import UNIVERSAL

PCHIP="raster_task.pchip"
PRODUCERS={CRESSMAN,UNIVERSAL,PCHIP}
from .raster_reconstruction_task import _utc_declared
from .station_series import _regular_times,_same_station,_station_location,station_target_from_dataset

BRIDGE="bridge.station_series"
B="baseline.temporal_calendar_knn"
STAGE="_executor_cressman_hourly_calendar_stage"
ROOT="_executor_cressman_hourly_calendar_original"
RECEIPT="verified_cressman_original_gaps"


def route(rows,b):
    if len(rows)!=4 or b["operation"]!=B or b["parameters"] or len(b["parents"])!=1:
        return None
    bridge=rows[b["parents"][0]]
    if (bridge["operation"]!=BRIDGE or bridge["parameters"]!={"series_kind":"hourly"}
            or len(bridge["parents"])!=1):
        return None
    key,=bridge["parents"]
    a=rows[key]
    if a["operation"] not in PRODUCERS or a["parameters"] or len(a["parents"])!=1:
        return None
    root=rows[a["parents"][0]]
    if root["operation"]!="source":
        return None
    original=root["parameters"]["source"]
    if original.startswith("source") and original[6:].isdigit():
        return key,int(original[6:])


def _prior(context,raw):
    p=context.parameters
    train=(p.get("prior_resources") or {}).get("training_reference")
    if train is None:
        train=p.get("training_reference")
    if (train is None or not hasattr(train,"data_vars") or not p.get("allow_training")
            or p.get("fitted_state") is not None or p.get("entity_history") is not None
            or not _identity(train) or _identity(train)==_identity(raw)
            or (context.observations is not None and _identity(train)==_identity(context.observations))
            or train.attrs.get("ecodata_resource_for")!=raw.attrs.get("source_id")
            or train.attrs.get("ecodata_resource_variable")!=context.variable
            or context.validation_reference is not None):
        raise SchemaError("Hourly Cressman CalendarKNN needs separate original earlier measured history at the actual selected site, not reused or held values")
    return train


def prepare(context,identifier=None):
    from .native_metpy_daily import _axes,_quantity
    from .station_batch_metpy import checked_network
    from .station_series import validate_station_history_binding

    original,=context.sources
    ds=original.dataset;f=ds.get(context.variable)
    grid=_axes(context.parameters.get("target_grid"))
    q=context.observations
    pchip=identifier==PCHIP
    geo=context.parameters.get("verified_station_target")
    if (f is None or f.dims!=("time","lat","lon") or set(f.coords)!=set(f.dims)
            or not 8<=f.time.size<=512 or f.size>262144 or not _quantity(f,"temperature")
            or not f.attrs.get("physical_definition")
            or f.attrs.get("temporal_semantics")!="instantaneous" or ds.attrs.get("crs")!="EPSG:4326"
            or not _identity(ds) or _identity(ds)==_identity(grid) or original.history or context.auxiliaries
            or _protected(ds.attrs,f.attrs,f.time.attrs) or not _utc_declared(ds,f)
            or "time_bounds" in ds or f.time.attrs.get("bounds") or f.time.encoding.get("bounds")
            or (not pchip and context.parameters.get("observation_crs")!="EPSG:4326")
            or (q is not None if pchip else not isinstance(q,pd.DataFrame)) or not isinstance(geo,dict)
            or any(not np.array_equal(grid[a],context.target_lat if a=="lat" else context.target_lon)
                   or geo.get(a) not in grid[a].values for a in ("lat","lon"))):
        raise SchemaError("Hourly Cressman CalendarKNN needs actual native UTC and an independently surveyed identical target centre")
    t=_regular_times(ds,f,np.timedelta64(1,"h"))
    history=_prior(context,ds)
    _same_station(station_target_from_dataset(history,context.variable),geo)
    validate_station_history_binding(history,ds,context.variable,geo,cutoff=pd.Timestamp(t[0]))
    if pchip:
        complete=np.isfinite(f.values).all(axis=(1,2))
        blank=np.isnan(f.values).all(axis=(1,2))
        if (not 8<=len(t)<=96 or not complete[0] or not complete[-1] or not blank.any()
                or not (complete|blank).all() or blank.sum()>12
                or f.attrs.get("spatial_semantics")!="grid_estimate"
                or ds.attrs.get("source_role") not in {"simulation","forecast","model_estimate"}
                or any(not f[k].values[0]<grid[k].values[0]<=grid[k].values[-1]<f[k].values[-1] for k in ("lat","lon"))):
            raise SchemaError("Calendar PCHIP needs bounded actual missing whole UTC frames, actual in-domain centers and never partially fabricated models")
        retained=f.isel(time=np.flatnonzero(complete))
        return retained,grid,[None]*int(complete.sum()),complete
    q_clock=np.unique(pd.to_datetime(q.time,errors="raise",utc=True,format="mixed").dt.tz_localize(None))
    keep=np.isin(t,q_clock)
    if (not np.isin(q_clock,t).all() or keep.sum()<7 or len(t)-keep.sum()>12
            or not keep[0] or not keep[-1] or keep.all()
            or q.station_id.astype(str).str.casefold().eq(geo["entity_id"].strip().casefold()).any()
            or ((q.latitude==geo["lat"]) & (q.longitude==geo["lon"])).any()):
        raise SchemaError("Hourly Cressman needs real nearby independent stations and actual bounded missing whole UTC cohorts, not replaced target measurements")
    retained=f.isel(time=np.flatnonzero(keep))
    network=checked_network(q,ds,retained)
    return retained,grid,network,keep


def compute(context,plugin,proof):
    from .station_batch_metpy import run_actual

    f,g,network,keep=proof
    orig=context.sources[0].dataset
    subset=replace(context,sources=(EcoDataBundle(orig.isel(time=np.flatnonzero(keep))),))
    if plugin.spec.id==PCHIP:
        from .station_spatial_hourly_successor import compute as run_spatial_anchors

        result=run_spatial_anchors(subset,plugin,(f,g,network))
    else:
        result=run_actual(subset,plugin,(f,g,network))
    expanded=result.data.dataset.reindex(time=orig.time)
    if plugin.spec.id==PCHIP:
        result=replace(result,report={**result.report,"backend":"SciPy PCHIP",
                                      "missing_whole_model_frames_preserved":True})
    tick=np.asarray(orig.time.values)
    if not np.array_equal(np.isnan(expanded[context.variable]).all(("lat","lon")).values,~keep):
        raise SchemaError("Cressman output must preserve exactly the native absent cohorts until CalendarKNN")
    more={**result.report,RECEIPT:[str(t) for t in tick[~keep]],
          "unavailable_is_not_a_measured_zero":True,"clock_template_values_not_used":True}
    event=replace(result.data.history[-1],parameters=more,output_rows=expanded[context.variable].size)
    return replace(result,data=replace(result.data,dataset=expanded,history=(event,)),report=more)


def bind(context,raw,original_observations):
    current,=context.sources
    original=raw.dataset
    f=original[context.variable]
    d=current.dataset
    before=current.history
    p=context.parameters
    geo=p.get("verified_station_target")
    if (len(before)!=2 or before[0].method not in PRODUCERS or before[1].method!=BRIDGE
            or not isinstance(geo,dict) or (before[0].method!=PCHIP and not _identity(original_observations))
            or d[context.variable].dims!=("time",) or not np.array_equal(f.time,d.time)
            or _identity(original)!=_identity(d)
            or d[context.variable].attrs.get("spatial_semantics")!="point_estimate"
            or before[-1].parameters.get("selected_parent_grid_coordinate")!=[geo["lat"],geo["lon"]]):
        raise SchemaError("CalendarKNN needs the exact live station-interpolation centre extraction, not a substituted point or old saved estimate")
    gaps=[str(t) for t in d.time.values[np.isnan(d[context.variable].values)]]
    if not gaps or gaps!=list(before[0].parameters.get(RECEIPT,())):
        raise SchemaError("Only true absent Cressman source cohorts are eligible for calendar recovery")
    history=(p.get("prior_resources") or {}).get("training_reference")
    if history is None:
        history=p.get("training_reference")
    if before[0].method!=PCHIP and _identity(history)==_identity(original_observations):
        raise SchemaError("CalendarKNN cannot reuse the current Cressman observed sensor file in its earlier fit")
    _same_station(_station_location(d,context.variable),geo)
    cut=pd.Timestamp(f.time.values[0])
    if p.get("station_history_application_start") is not None:
        cut=min(cut,pd.Timestamp(p["station_history_application_start"]))
    return replace(context,parameters={**p,"station_history_application_start":cut.isoformat()})
