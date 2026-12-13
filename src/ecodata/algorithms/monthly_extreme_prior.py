"""Earlier daily climate replay for verified native monthly→Extreme, DQM or Scaling."""
from dataclasses import replace

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from .native_nearest_edk import _protected
from .prior_graph_replay import (_daily_recovery_quantile_inputs, _extreme_recovered_away_from_clusters,
                                 DAILY_FFILL_QUANTILE_PREFIX, _training_only, _window)
from .station_series import _station_location,_same_station

A="reconstruction.daily_month_mean"
B="bias.xsdba_extreme"
DQM="bias.xsdba_dqm"
SCALING="bias.xsdba_scaling"
CONSUMERS=frozenset({B,DQM,SCALING})
CLIMATE="monthly_climate_reference"
KEY="_native_monthly_climate_before_extreme"
TOKEN_KEY="_native_monthly_extreme_exact_replay_token"
TOKEN=object()


def compilation(records,context):
    selected={}
    for k,b in records.items():
        if b["operation"] not in CONSUMERS or len(b["parents"])!=1:
            continue
        a_key=b["parents"][0];a=records[a_key]
        if a["operation"]!=A:
            continue
        if (len(a["parents"])!=1 or records[a["parents"][0]]["operation"]!="source"
                or sum(a_key in row["parents"] for row in records.values())!=1
                or a["parameters"].get("max_gap_days",1)!=1
                or context.parameters.get("fitted_state") is not None or context.validation_reference is not None
                or "_workflow_calendar_window" in context.parameters):
            raise ValueError("Monthly climatology correction needs the exact live unscored same-site recipe with independently supplied earlier files, not an old state")
        index=int(records[a["parents"][0]]["parameters"]["source"][6:])
        selected[a_key]=(index,"fit_climate",b["operation"])
        selected[k]=(index,"verified_replay",b["operation"])
    return selected


def _rows(ds,v):
    if any(_protected(m.attrs) or str(m.attrs.get("protected","")).casefold() in {"true","1"}
           for m in (ds,*ds.variables.values())):
        raise ValueError("Protected observations cannot define monthly climate or the Extreme fit")
    for key in ("split","partition","data_split","dataset_split"):
        if key in ds and (ds[key].size>1_000_000 or not np.isin(
                np.char.lower(np.char.strip(ds[key].values.astype(str))),
                ["train","development","application"]).all()):
            raise ValueError("Protected or undeclared rows cannot be reused for climate/tail fitting")


def _inputs(context,raw):
    from .prior_graph_replay import _bounds

    v=context.variable;resources=context.parameters.get("prior_resources") or {}
    if set(resources)!={CLIMATE,"historical_simulation","training_reference"} or not all(
            isinstance(ds,xr.Dataset) for ds in resources.values()):
        raise ValueError("Correction after monthly climatology needs a separate earliest gauge climate, original earlier forecast and independent paired earlier gauge")
    first,hist,ref=(resources[k] for k in (CLIMATE,"historical_simulation","training_reference"))
    _rows(raw,v)
    app=_station_location(raw,v)
    if not context.parameters.get("verified_station_target"):
        raise ValueError("Extreme monthly recovery needs a genuinely checked original site")
    _same_station(app,context.parameters["verified_station_target"])
    for name,ds in ((CLIMATE,first),("historical_simulation",hist),("training_reference",ref)):
        _rows(ds,v)
        _training_only(ds,v,name)
        _window(ds,v,pd.Timestamp(raw.time_bounds.values[0,0]))
        _same_station(app,_station_location(ds,v,measured=name!="historical_simulation"))
        if (ds.attrs.get("ecodata_resource_for")!=raw.attrs.get("source_id")
                or ds.attrs.get("ecodata_resource_variable")!=v):
            raise ValueError("Monthly Extreme resources must explicitly identify the original modeled site and variable")
    if (hist.attrs.get("source_id")!=app["source_id"]
            or len({app["source_id"],first.attrs["source_id"],ref.attrs["source_id"]})!=3):
        raise ValueError("Monthly Extreme requires two genuinely separate measured earlier cohorts and the same original forecast source")
    _daily_recovery_quantile_inputs(raw,hist,ref,v,DAILY_FFILL_QUANTILE_PREFIX,native_extreme=True)
    # Validate oldest gauge with the same daily UTC/physical contract. Do not
    # allow a prior model fill or interpolation into any fit observation.
    _daily_recovery_quantile_inputs(raw,hist,first,v,DAILY_FFILL_QUANTILE_PREFIX,native_extreme=True)
    if (not np.array_equal(_bounds(hist,v),_bounds(ref,v))
            or first.time_bounds.values[-1,1]>=hist.time_bounds.values[0,0]):
        raise ValueError("Oldest gauge climate must be separate from the paired earlier data and all corresponding true UTC dates must match")
    tick=pd.DatetimeIndex(first.time.values)
    end=pd.Timestamp(first.time_bounds.values[-1,1])
    if (len(tick) not in (365,366) or (tick[0].month,tick[0].day,end.month,end.day)!=(1,1,1,1)
            or end.year!=tick[0].year+1 or len(hist.time)<730):
        raise ValueError("Monthly Extreme needs a complete independent earliest UTC climate year and at least two earlier paired annual spans")
    state=xr.Dataset(dict(month_mean=first[v].groupby("time.month").mean()),attrs=dict(
        unit="mm/day",retained_entity_id=app["entity_id"],calibration_source_id=app["source_id"],
        training_end=str(first.time.values[-1])))
    return state,hist,ref


def bind(context,outer,scope,monthly_plugin):
    v=context.variable
    algorithm=scope[2]
    raw=outer.sources[scope[0]].dataset
    state,hist,ref=_inputs(context,raw)
    if scope[1]=="fit_climate":
        return replace(context,parameters=dict(context.parameters,fitted_state=state,max_gap_days=1))
    current=context.sources[0]
    if (not current.history or current.history[-1].method!=A
            or current.history[-1].parameters.get("max_gap_days")!=1):
        raise ValueError("Correction needs the actual same monthly preprocessor, not a detached filled series")
    early=monthly_plugin.run(replace(context,sources=(EcoDataBundle(hist),),
                 parameters=dict(fitted_state=state,max_gap_days=1,verified_station_target=context.parameters["verified_station_target"]))).data.dataset
    for src,product in ((raw,current.dataset),(hist,early)):
        a,b=src[v].values,product[v].values
        missing=np.isnan(a)
        key=product[v].attrs.get("recovery_mask")
        chosen=state.month_mean.sel(month=pd.DatetimeIndex(src.time.values).month).values
        if (key not in product or not np.array_equal(product[key].values.astype(bool),missing)
                or not np.array_equal(a[~missing],b[~missing]) or not np.array_equal(b[missing],chosen[missing])
                or not np.array_equal(src.time_bounds,product.time_bounds)):
            raise ValueError("Actual monthly replay must recover only isolated original missing days from the independent earlier climate")
        if algorithm==B:
            _extreme_recovered_away_from_clusters(src,product,v,context.parameters.get("cluster_thresh"))
    proof=dict(operations=[A],training_records=int(len(early.time)),separate_earliest_measured_climate=True,
          used_application_values_for_fitting=False)
    if algorithm==B:
        proof["reconstructed_days_do_not_bridge_wet_clusters"]=True
    key="native_monthly_"+algorithm.rsplit("_",1)[-1]
    histories=dict(resource_preparation={**context.parameters.get("resource_preparation",{}),key:proof})
    return replace(context,parameters=dict(context.parameters,training_reference=ref[v].assign_attrs(split="train"),
             historical_simulation=early[v].assign_attrs(split="train"),calibration_source_id=raw.attrs["source_id"],
             **{TOKEN_KEY:TOKEN},**histories))
