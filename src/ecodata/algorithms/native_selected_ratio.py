"""Bind a genuine UTC row selection to its independently fixed earlier station fit."""
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from .native_preprocessed_ratio import MONTHLY, RATIO, verify_inputs

SELECT = "bridge.select_time"
POLICY = "independent_complete_earlier_utc_year"


def compile_exact(records, row):
    if row["operation"] not in {MONTHLY, RATIO} or len(row["parents"]) != 1:
        return None
    first = records[row["parents"][0]]
    if first["operation"] != SELECT:
        return None
    if (len(first["parents"]) != 1 or records[first["parents"][0]]["operation"] != "source"
            or set(first["parameters"]) != {"timestamps"} or row["parameters"].get("replay_training_prefix") is False):
        raise ValueError("Selected station ratio requires a live exact UTC selector on one original model, not stale state")
    return dict(root=int(records[first["parents"][0]]["parameters"]["source"][6:]),
                timestamps=first["parameters"]["timestamps"],algorithm=row["operation"])


def bind(context, executor, spec):
    from .prior_graph_replay import _bounds,_clock,_fit_series_state,validate_replay_binding

    params=context.parameters
    history=params.get("prior_resources") or {}
    v=context.variable
    if (not all(isinstance(history.get(k),xr.Dataset) for k in ("historical_simulation","training_reference"))
            or params.get("fitted_state") is not None or params.get("observation_state_update")
            or context.validation_reference is not None):
        raise ValueError("Selected station ratio requires original earlier model and independent measured year, not pre-fitted state")
    original=executor.context.sources[spec["root"]]
    if original.history:
        raise ValueError("Selected station ratio needs one untouched original source")
    raw=original.dataset
    current=context.sources[0]
    old,gauge=(history[k] for k in ("historical_simulation","training_reference"))
    cutoff=pd.Timestamp(_clock(raw[v])[0])
    for role,ds in (("historical_simulation",old),("training_reference",gauge)):
        validate_replay_binding(role,ds,raw,v,cutoff)
        if (ds.attrs.get("ecodata_training_window_policy")!=POLICY
                or ds.attrs.get("ecodata_resource_for")!=raw.attrs["source_id"]
                or ds.attrs.get("ecodata_resource_variable")!=v):
            raise ValueError("Selected station ratio requires a separately declared earlier full UTC year, not dates selected by trial")
    rule=dict(method=SELECT,monthly=True)
    verify_inputs(rule,raw,old,gauge,v)
    d=current.dataset
    requested=pd.DatetimeIndex(pd.to_datetime(spec["timestamps"],errors="raise"))
    if requested.tz is not None:
        requested=requested.tz_convert("UTC").tz_localize(None)
    if params.get("_workflow_calendar_window") is not None:
        start,stop,members=params["_workflow_calendar_window"]
        days=requested.normalize()
        valid=(days>=pd.Timestamp(start))&(days<pd.Timestamp(stop))
        if members:
            valid &= days.isin(pd.DatetimeIndex(members))
        requested=requested[valid]
    t=_clock(d[v])
    if (not current.history or current.history[-1].method!=SELECT or not t.equals(requested)
            or not t.isin(_clock(raw[v])).all() or not np.isfinite(raw[v]).all()
            or np.any(raw[v].values<0)):
        raise ValueError("Selected station ratio requires actual exact finite original UTC selection, never another date")
    exact=raw.sel(time=t)
    if (not np.array_equal(exact[v],d[v]) or not np.array_equal(_bounds(exact,v),_bounds(d,v))
            or not np.array_equal(exact.lat,d.lat) or not np.array_equal(exact.lon,d.lon)):
        raise ValueError("Selected station ratio cannot change or invent original coordinates, values, or daily UTC bounds")
    prior=_clock(old[v])
    key=sha256(f"{SELECT}:{POLICY}:{spec['algorithm']}:{raw.attrs['source_id']}".encode()).hexdigest()
    state=_fit_series_state(spec["algorithm"],old,gauge,d,v,prior,key)
    state.attrs.update(retained_latitude=float(d.lat.item()),retained_longitude=float(d.lon.item()))
    a=state.get("monthly_ratio",state.get("mean_ratio"))
    if not np.isfinite(a).all() or not (a>0).all():
        raise ValueError("Selected station ratio needs positive finite independent calibration; zero would erase the model signal")
    receipt=dict(geometry_and_coverage_only=True,selected_dates=len(t),earlier_UTC_days=len(prior),
                earlier_start=str(prior[0]),earlier_end=str(prior[-1]),unchanged_native_values_and_bounds=True,
                measured_source_id=gauge.attrs["source_id"],used_application_values_for_fitting=False,policy=POLICY)
    from .series_fusion import SELECTED_RATIO_KEY
    return replace(context,parameters={**params,"fitted_state":state,SELECTED_RATIO_KEY:receipt,
        "resource_preparation":{**params.get("resource_preparation",{}),"verified_native_selected_ratio":receipt}},
        sources=(EcoDataBundle(d,current.history),))
