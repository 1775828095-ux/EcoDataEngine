"""Same-operator replay on actual surveyed calendar-month rain totals."""
from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from .native_nearest_edk import _identity
from .native_preprocessed_ratio import _held
from .xclim_monthly_support import _one_month,_one_period_per_selected_month,require_matching_monthly_support
from .station_series import _intervals,_regular_times,_same_station,_station_location

A="temporal.xclim_statistics"
B="bias.prior_series_affine"
PARAMETERS={"statistic":"sum","target_frequency":"MS","temporal_semantics":"interval_total","ape_complete_periods":True}


def recipe(params):
    return set(params)==PARAMETERS.keys() and _one_month(params["target_frequency"]) and all(
        params[key]==value for key,value in PARAMETERS.items() if key!="target_frequency") and params["ape_complete_periods"] is True


def public(graph):
    if len(graph["nodes"])!=2:return False
    a,b=graph["nodes"]
    return (a["algorithm"]==A and b["algorithm"]==B and b["parents"]==[a["id"]] and graph["output"]==b["id"]
            and len(a["parents"])==1 and a["parents"][0].startswith("source:") and recipe(a["parameters"]))


def original(ds,var,measured):
    f=ds[var]
    if (not _identity(ds) or _held(ds,f) or f.dims!=("time",) or ds.attrs.get("crs")!="EPSG:4326"
            or f.attrs.get("units")!="mm" or f.attrs.get("spatial_semantics")!=("point" if measured else "point_estimate")
            or f.attrs.get("physical_variable")!="precipitation_amount" or f.attrs.get("temporal_semantics")!="interval_total"
            or not f.attrs.get("physical_definition") or not np.isfinite(f).all() or np.any(f.values<=0)
            or any(m.get(k) for m in (ds.attrs,f.attrs) for k in ("spatial_statistic","algorithm_id","bias_adjustment_applied","recovery_mask"))
            or (not measured and ds.attrs.get("source_role") not in {"forecast","simulation","model","model_estimate"})):
        raise ValueError("Monthly station affine needs actual wet-day original same-site complete model amounts and independent measured depths in mm")
    t=_regular_times(ds,f,np.timedelta64(1,"D"))
    _,edges,pos=_intervals(ds,t,np.timedelta64(1,"D"),required=True)
    if pos!=0 or not np.array_equal(t,t.astype("datetime64[D]")):
        raise ValueError("Monthly station affine needs true 24-hour midnight-start UTC input")
    return _station_location(ds,var,measured=measured),edges.values


def finish_month(ds,out,var):
    f=out[var]
    phase=_one_period_per_selected_month(f)
    after=ds[var].resample(time="MS").sum()
    if (out.attrs.get("source_id")!=ds.attrs.get("source_id") or f.dims!=("time",)
            or f.attrs.get("units")!="mm" or f.attrs.get("statistic")!="sum" or not np.array_equal(f.time,after.time)
            or not np.array_equal(out.time_bounds,phase) or not np.allclose(f.values,after.values,rtol=0,atol=1e-8)):
        raise ValueError("Actual monthly xclim must sum only the original complete daily intervals, never reinterpret a daily prior or fake monthly label")
    for c in ("lat","lon"):
        if c in out.coords and (out[c].ndim or out[c].item()!=ds[c].item()):
            raise ValueError("Actual monthly model/statistic moved its surveyed location")
    out=out.assign_coords(lat=ds.lat,lon=ds.lon)
    out[var].attrs=dict(out[var].attrs,physical_definition="Precipitation depth over each complete surveyed UTC calendar month",cell_methods="time: sum")
    enc={"units": "days since 2000-01-01"}
    out.time.encoding.update(enc);out.time_bounds.encoding.update(enc)
    return out


def bind(context,executor,prefix,raw,historical,reference,application,cutoff):
    from .autonomous_decision import Executor
    from .prior_graph_replay import _VERIFIED_STATION_GRID_SERIES_REPLAY
    from .quality_aware import fit_affine_source

    var=context.variable
    p=context.parameters
    sites,bounds=zip(*[original(d,var,measured=(j==2)) for j,d in enumerate((raw,historical,reference))])
    for site in sites[1:]:_same_station(sites[0],site)
    if (_identity(reference)==_identity(raw) or reference.attrs.get("ecodata_resource_for")!=raw.attrs["source_id"]
            or not np.array_equal(bounds[1],bounds[2]) or bounds[1][-1,1]>bounds[0][0,0]
            or p.get("fitted_state") is not None or p.get("observation_state_update")):
        raise ValueError("Monthly prior affine requires separate earlier aligned measured intervals and a new same-reducer fit")
    d=finish_month(raw,application,var)
    def replay(ds):
        local=replace(executor.context,sources=(EcoDataBundle(ds),),parameters={},observations=None,
                      validation_reference=None,validation_role=None,input_quality=None,auxiliaries=())
        caller=Executor(local,executor.registry,account=executor.account,phase=executor.phase,defer_resource_preparation=True)
        product,trace=caller.execute(prefix["records"],prefix["sink"])
        executor.calls+=caller.calls
        if [e["operation"] for e in trace if e["operation"]!="source"]!=[A]:
            raise ValueError("Earlier monthly fit must run the same original actual xclim statistic")
        return finish_month(ds,product,var)
    model,gauge=(replay(x) for x in (historical,reference))
    require_matching_monthly_support(d,d[var],model[var],gauge[var])
    if len(model.time)<24 or np.ptp(model[var].values)<.1 or np.ptp(gauge[var].values)<.1:
        raise ValueError("Monthly station affine needs at least 24 actual earlier whole populated and varying months")
    slope,intercept=map(float,fit_affine_source(model[var].values,gauge[var].values))
    if not np.isfinite([slope,intercept]).all() or slope<=0 or intercept<0:
        raise ValueError("Wet monthly stage requires a positive slope and nonnegative intercept, not silent clipping or dry rain invention")
    identity=raw.attrs["source_id"]
    x=d[var]
    provenance=dict(spatial_semantics="point_estimate",source_role="model_estimate",ecodata_resource_provenance="model_estimate")
    x.attrs.update(provenance);d.attrs.update(provenance)
    digest=sha256(json.dumps(prefix["records"],sort_keys=True,default=str).encode()).hexdigest()
    state=xr.Dataset(dict(affine_slope=xr.DataArray(slope),affine_intercept=xr.DataArray(intercept)),
                 attrs=dict(training_end=str(model.time.values[-1]),calibration_source_id=identity,
                            retained_entity_id=sites[0]["entity_id"],unit="mm",replay_prefix_sha256=digest,replay_fit_method="affine"))
    info=dict(status="REFITTED_ON_REPLAYED_HISTORY",operations=[A],prefix_sha256=digest,training_records=len(model.time),
              original_earlier_daily_records=len(historical.time),true_cohort="same surveyed UTC calendar-month total",
              original_application_start=str(cutoff),affine_slope=slope,affine_intercept=intercept,
              independent_measured_source_id=reference.attrs["source_id"],used_application_values_for_fitting=False)
    return replace(context,sources=(EcoDataBundle(d,context.sources[0].history),),parameters={**p,"fitted_state":state,
                   "resource_preparation":{**p.get("resource_preparation",{}),"prior_graph_replay":info},
                   "_verified_station_grid_series_replay":_VERIFIED_STATION_GRID_SERIES_REPLAY})


def month_blocks(days):
    """Consecutive complete UTC months computed from availability only."""
    available=set(days)
    if not available:return []
    idx=pd.DatetimeIndex(sorted(days))
    blocks=[]
    for first in pd.date_range(idx[0].normalize().replace(day=1),idx[-1],freq="MS"):
        end=first+pd.offsets.MonthBegin()
        entries=tuple(x.strftime("%Y-%m-%d") for x in pd.date_range(first,end-pd.Timedelta(days=1)))
        if set(entries)<=available:
            blocks.append(entries)
    return blocks
