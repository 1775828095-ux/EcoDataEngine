"""Locally verify real UTC gap roles for complementary station baselines."""
from dataclasses import dataclass,replace

import numpy as np
import pandas as pd

from ecodata.core.schemas import EcoDataBundle
from ecodata.core.exceptions import SchemaError
from .native_nearest_edk import _identity
from .native_preprocessed_ratio import _held
from .station_series import _hourly_definition,_regular_times,_same_station,_station_location
from .temporal_kernels import reconstruct


COMPILED="_compiled_native_disjoint_hour_backup"
BOUND="_verified_native_disjoint_hour_backup"
SELECT="bridge.select_time"
SEMANTIC="temporal.semantic"
KEEP_GEOMETRY={SELECT,SEMANTIC}
PRODUCERS={"baseline.temporal_linear","baseline.temporal_ffill",*KEEP_GEOMETRY}
CONSUMERS={"baseline.temporal_hour_median","baseline.temporal_calendar_knn"}
EARLY="short_hour_recovery_mask"
LATE="prior_hour_backup_mask"


@dataclass(frozen=True)
class Verified:
    source_a: str
    prior_gauge: str
    short_filled: np.ndarray
    before_b_missing: np.ndarray
    allow_phase_retention: bool


def compilation(records,key,sources,v,*,terminal):
    b=records[key]
    if b["operation"] not in CONSUMERS or len(b["parents"])!=1:
        return None
    a=records[b["parents"][0]]
    bridged=False
    if a["operation"]=="bridge.station_series":
        if (len(a["parents"])!=1 or a["parameters"].get("series_kind")!="hourly"
                or set(a["parameters"])-{"series_kind","_ape_resources"}):
            return None
        bridged=True
        a=records[a["parents"][0]]
    if a["operation"] not in PRODUCERS or len(a["parents"])!=1:
        return None
    raw=records[a["parents"][0]]
    if raw["operation"]!="source":
        return None
    i=int(raw["parameters"]["source"][6:])
    d=sources[i].dataset
    f=d.get(v)
    if (f is None or f.dims!=("time",) or f.attrs.get("physical_variable")!="air_temperature"
            or f.attrs.get("units")!="K" or f.attrs.get("spatial_semantics")!="point"):
        return None
    op=a["operation"];params=a["parameters"]
    if op==SELECT:
        if set(params)!={"timestamps"}:
            raise ValueError("Hourly selector needs explicit native UTC labels")
    elif op==SEMANTIC:
        if params != {"target_time_frequency":"1h"}:
            return None  # A different semantic output is not this half-hour integration.
    elif params:
        raise ValueError("Native hourly backup does not change labels or use an alternate A recipe")
    from . import station_semantic_calendar

    if (b["operation"] == station_semantic_calendar.KNN and not bridged and op in KEEP_GEOMETRY
            and _legacy_end_labelled_calendar(d,v,op)):
        # The direct original selector/aggregation is owned by the existing
        # calendar proof for authentic interval-end labels. It binds the
        # history against the *original* application, not its selected tail.
        return None
    return (i,op,bool(terminal),bridged,params)


def _legacy_end_labelled_calendar(d,v,op):
    from .station_semantic_calendar import _point
    from .station_series import _intervals

    if not _point(d,v) or d[v].attrs.get("temporal_semantics")!="interval_mean":
        return False
    for minutes in ((60,) if op==SELECT else (15,30)):
        step=np.timedelta64(minutes,"m")
        try:
            t=_regular_times(d,d[v],step)
            _,bounds,position=_intervals(d,t,step,required=True)
        except (ValueError,KeyError,TypeError,SchemaError):
            continue
        if position==1 and (op==SELECT or (
                bounds.values[0,0]==bounds.values[0,0].astype("datetime64[h]")
                and bounds.values[-1,1]==bounds.values[-1,1].astype("datetime64[h]"))):
            return True
    return False


def _checked_clock(d,v,*,measured=False,step=np.timedelta64(1,"h")):
    f=d[v]
    if (_held(d,f) or f.dims!=("time",) or f.attrs.get("units")!="K"
            or f.attrs.get("physical_variable")!="air_temperature" or f.attrs.get("spatial_semantics")!="point"
            or not f.attrs.get("physical_definition")
            or not _identity(d) or d.attrs.get("crs")!="EPSG:4326" or np.isinf(f).any()
            or any(m.get(k) for m in (d.attrs,f.attrs) for k in ("fusion_method","calibration_signature","bias_adjustment_applied"))):
        raise ValueError("Complementary hourly backup needs one native physical station, known Kelvin units and no held data")
    from .station_series import _intervals

    t=_regular_times(d,f,step)
    if step == np.timedelta64(1, "h"):
        # Retain the native hourly contract, including the mean alias and
        # dataset-level defaults when no field-specific definition exists.
        temporal, b, position = _hourly_definition(d, f, t)
    else:
        _, b, position = _intervals(d, t, step, required=True)
        temporal = f.attrs.get("temporal_semantics")
    aligned=t.astype("datetime64[m]").astype("int64") % int(step/np.timedelta64(1,"m"))
    if (temporal!="interval_mean" or b is None or position!=0
            or not np.array_equal(t,t.astype("datetime64[m]")) or np.any(aligned)
            or f.attrs.get("source_role",d.attrs.get("source_role")) not in
                 ({"measured","observations","observation","station_observations"} if measured
                  else {"measured","forecast","simulation","model_estimate","model"})):
        raise ValueError("Complementary hourly backup needs real UTC hour-start temperature mean intervals")
    return _station_location(d,v,measured=measured),t,b.values


def bind(context,sources,scope):
    if scope is None:
        return context,None
    i,A,terminal,bridged,recipe=scope
    original=sources[i]
    child=context.sources[0]
    p=context.parameters
    source=original.dataset
    g=(p.get("prior_resources") or {}).get("training_reference")
    v=context.variable
    method="temporal.semantic_resample" if A==SEMANTIC else A
    expected=(method,"bridge.station_series") if bridged else (method,)
    if (original.history or tuple(e.method for e in child.history)!=expected
            or any(source[v].attrs.get(k) for k in ("recovery_mask","native_baseline_linear_rainfill","native_baseline_ffill_rainfill"))
            or g is None or not p.get("allow_training") or context.validation_reference is not None):
        raise ValueError("Complementary hourly backup requires actual A and separately bound original earlier observations")
    if bridged and any(child.history[-1].parameters.get(k)!=wanted for k,wanted in
                       (("mode","hourly"),("sampling","unchanged station"),("created_measurements",False),
                        ("time_bounds_verified",True))):
        raise ValueError("Hourly backup station bridge must keep the actual original point, clock and values")
    raw_site,t,bounds=_checked_clock(source,v,step=np.timedelta64(30,"m") if A==SEMANTIC else np.timedelta64(1,"h"))
    origin=_identity(source)
    previous,h,hb=_checked_clock(g,v,measured=True)
    _same_station(raw_site,previous)
    if (origin==_identity(g) or g.attrs.get("ecodata_resource_for")!=source.attrs["source_id"]
            or g.attrs.get("ecodata_resource_variable")!=v):
        raise ValueError("Complementary hourly backup needs an independent identified earlier measured station source")
    if p.get("station_history_application_start") is not None:
        cutoff=min(pd.Timestamp(t[0]),pd.Timestamp(p["station_history_application_start"]))
    else:
        cutoff=pd.Timestamp(t[0])
    qc=g.get("qc_flag")
    if (not np.isfinite(g[v]).all() or len(h)<7*24 or pd.Timestamp(hb[-1,1])>=cutoff
            or (qc is not None and not np.all(qc.values=="VALID"))
            or any(g[v].attrs.get(k) or g.attrs.get(k) for k in ("recovery_mask","estimate_kind","algorithm_id"))
            or g[v].attrs.get("physical_definition")!=source[v].attrs.get("physical_definition")):
        raise ValueError("Complementary hourly backup needs earlier complete true measured history, never locked, recovered or application data")
    d=child.dataset
    actual=d[v].values
    actual_site,d1,bounds_actual=_checked_clock(d,v)
    _same_station(raw_site,actual_site)
    if A==SELECT:
        requested=pd.DatetimeIndex(pd.to_datetime(recipe["timestamps"],errors="raise"))
        if requested.tz is not None:
            requested=requested.tz_convert("UTC").tz_localize(None)
        wanted=requested[requested.isin(t)]
        if not wanted.equals(pd.DatetimeIndex(d1)) or child.history[0].parameters.get("interpolated") is not False:
            raise ValueError("Hourly selector cannot create, interpolate or replace original UTC labels")
        j=pd.DatetimeIndex(t).get_indexer(wanted)
        a=source[v].values[j];bounds=bounds[j];t=t[j]
    elif A==SEMANTIC:
        if len(t)%2 or t[0]!=t[0].astype("datetime64[h]") or t[-1]+np.timedelta64(30,"m")!=bounds[-1,1]:
            raise ValueError("True half-hour station aggregation needs two complete native labels per actual UTC output hour")
        a=source[v].values.reshape(-1,2).mean(axis=1)
        t=t[::2];bounds=np.column_stack((bounds[::2,0],bounds[1::2,1]))
    else:
        a=reconstruct(source[v].to_series(),A.removeprefix("baseline.temporal_")).to_numpy()
    mask_a=(np.zeros(len(d1),dtype=bool) if A in KEEP_GEOMETRY else
            ~np.isfinite(source[v].values)&np.isfinite(actual))
    if (_identity(d)!=origin or not np.array_equal(t,d1) or not np.array_equal(bounds,bounds_actual)
            or not np.allclose(actual,a,rtol=0,atol=1e-10,equal_nan=True)
            or (A not in KEEP_GEOMETRY and child.history[0].parameters.get("filled")!=int(mask_a.sum()))):
        raise ValueError("Complementary hourly backup requires actual retained or aggregated A values at their original UTC supports")
    state=Verified(A,g.attrs["source_id"],mask_a,~np.isfinite(actual),
                   terminal and p.get("_workflow_calendar_window") is not None)
    return replace(context,parameters={**p,BOUND:state}),state


def finish(ctx,result,state):
    d=result.data.dataset.copy(deep=False);v=ctx.variable
    vals=d[v].values
    previous=ctx.sources[0].dataset[v].values
    if not np.array_equal(vals[~state.before_b_missing],previous[~state.before_b_missing]) or not np.isfinite(vals).all():
        raise ValueError("Prior hourly backup must only fill unserved native hours and leave all actual A values intact")
    if EARLY in d or LATE in d:
        raise ValueError("Existing short/long hourly lineage cannot be overwritten")
    d[EARLY]=("time",state.short_filled.astype("uint8"),dict(units="1",method=state.source_a))
    d[LATE]=("time",state.before_b_missing.astype("uint8"),dict(units="1",earlier_measured_training_source_id=state.prior_gauge))
    role=("mixed_observation_and_model_estimate" if d.attrs.get("source_role")=="measured" else "model_estimate")
    roles=dict(source_role=role,ecodata_resource_provenance=role)
    d.attrs.update(roles);d[v].attrs=dict(d[v].attrs,**roles,hourly_short_mask=EARLY,hourly_prior_backup_mask=LATE)
    # Previously reported sensor sigma is not the uncertainty of a new B fill.
    stale=ctx.parameters.get("uncertainty_variable","uncertainty")
    if stale in d and stale!=v and d[stale].dims==("time",) and d[stale].attrs.get("uncertainty_kind")=="standard_deviation":
        d[stale]=d[stale].where(~d[LATE].astype(bool))
    report=dict(result.report,short_A_fills=int(state.short_filled.sum()),new_independent_B_fills=int(state.before_b_missing.sum()),
                modified_upstream_values=False,used_application_values_for_prior_fit=False,earlier_source_id=state.prior_gauge)
    return replace(result,data=EcoDataBundle(d,result.data.history),report=report)


def preserve_hourly_site(context,output):
    """Restore actual scalar coordinates on a true two-half-hours mean."""
    source=context.sources[0].dataset
    v=context.variable
    f=source[v]
    if (context.parameters.get("target_time_frequency")!="1h" or f.dims!=("time",)
            or f.attrs.get("physical_variable")!="air_temperature" or f.attrs.get("spatial_semantics")!="point"
            or f.attrs.get("units")!="K" or not f.attrs.get("physical_definition")
            or not all(k in f.coords and not f[k].dims for k in ("lat","lon"))):
        return output
    t=f.time.values
    if len(t)<4 or not np.all(np.diff(t)==np.timedelta64(30,"m")):
        return output
    try:
        _site,t,b=_checked_clock(source,v,step=np.timedelta64(30,"m"))
    except (ValueError,KeyError,TypeError,SchemaError):
        return output  # The exact downstream scope still rejects unproved geometry.
    if (len(t)%2 or t[0]!=t[0].astype("datetime64[h]") or
            not np.array_equal(output.time.values,b[1::2,1])
            or not np.array_equal(output.time_bounds.values,np.column_stack((b[::2,0],b[1::2,1])))):
        return output  # Preserve legacy semantic aggregation outside the exact-hour handoff.
    # No station geometry inferred or looked up: these are the original
    # two unchanged location coordinates dropped by the aggregate backend.
    return output.assign_coords(lat=source.lat,lon=source.lon)
