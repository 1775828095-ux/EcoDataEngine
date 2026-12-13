"""Non-counting B54 follow-up: exact native Detail→verified real station gap ratio."""
from dataclasses import replace
from io import BytesIO
from pathlib import Path
import hashlib
import json
import os

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.algorithms.station_series import station_target_from_dataset
from ecodata.desktop.pair_processing import artifact
from ecodata.algorithms.detail_station_ratio_replay import ARCHIVES, A, B
from test_batch021_history_output_directions import graph,run
from test_batch052_balanced_detail_scaling import _detail
from test_workflow_weighted_daily_ffill import daily
from ecodata.algorithms.spatiotemporal_detail import Reconstruction

def _detail_rain(start,n):
    d,coarse,c,vis=_detail(start,n)
    v="precipitation"
    docs=[]
    for j,base in enumerate((d,c.sources[1].dataset,vis,coarse)):
        ds=base.rename({c.variable:v}).copy(deep=True)
        t,y,x=np.indices(ds[v].shape)
        ds[v].values[:]=4.21+.018*t+.42*y+.63*x+.021*y*x+.51*np.sin(.21*t+.38*j+.12*y*x)
        ds[v].attrs.update(units="mm/day",physical_variable="precipitation_amount",temporal_semantics="accumulation",
                           physical_definition="Daily precipitation water-equivalent depth",spatial_semantics="cell_mean")
        ds.attrs.update(time_basis="UTC")
        docs.append(ds)
    fine,peer,visible,area=docs
    peer[v].values[:]=np.repeat(np.repeat(area[v].values,2,axis=1),2,axis=2)
    r=Reconstruction(visible,area,dict(variable=v,target_lat=list(fine.lat.values),target_lon=list(fine.lon.values),
                        target_times=list(map(str,fine.time.values))))
    return replace(c,variable=v,sources=(EcoDataBundle(fine),EcoDataBundle(peer)),
                   model_constraints=dict(unit="mm/day",nonnegative=True),parameters=dict(reconstruction=r)),area

def rain_dates(start,n,source,offset=0.,missing=()):
    i=np.arange(n)
    d=daily(4.7+1.24*np.sin(.18*i)+.22*np.cos(.073*i)+.0035*i+offset,source)
    times=pd.date_range(start,periods=n,freq="D").values
    d=d.assign_coords(time=times)
    d.time.attrs.update(timezone="UTC",time_basis="UTC",bounds="time_bounds")
    d.time_bounds.values[:]=np.c_[times,times+np.timedelta64(1,"D")]
    d.attrs.update(source_role="measured",split="train")
    if missing:d.rain.values[list(missing)]=np.nan
    return d

NODES=(("A",A,["source:0","source:1"],dict(fine_index=0,detail_strength=.8)),
       ("B",B,["A","source:2"],dict(sampling="bilinear")))
LAT,LON=31.69,110.73

def specimen():
    c,anchor=_detail_rain("2025-02-01",28)
    h,old_anchor=_detail_rain("2022-01-01",100)
    v=c.variable
    def gauge(start,n,fail=()):
        raw=rain_dates(start,n,"independent-original-rain-gauge-B54-039",offset=1.47,missing=fail)
        ds=raw.drop_vars(["rain","uncertainty","lat","lon"]).assign_coords(lat=[LAT],lon=[LON])
        x=np.arange(n);values=raw.rain.values+ .37*np.sin(.15*x)+.063*np.cos(.68*x)
        ds[v]=(("time","lat","lon"),values[:,None,None],dict(raw.rain.attrs,
             physical_definition=c.sources[0].dataset[v].attrs["physical_definition"]))
        ds.attrs.update(station_id="verified-rain-gauge-039",source_role="measured")
        if not fail: ds.attrs.update(training_end=str(ds.time.values[-1]))
        return ds
    g0=gauge("2022-01-01",100);g1=gauge("2025-02-01",28,(5,7,13))
    existing=[s.dataset for s in c.sources]+[c.parameters["reconstruction"].fine,anchor,g1]
    earlier=[s.dataset for s in h.sources]+[h.parameters["reconstruction"].fine,old_anchor,g0]
    resources={k:p.assign_attrs(split="train",ecodata_resource_role=k,
             ecodata_resource_for=n.attrs["source_id"],ecodata_resource_variable=v) for k,n,p in zip(ARCHIVES,existing,earlier)}
    cx=replace(c,sources=(*c.sources,EcoDataBundle(g1)),target_lat=(LAT,),target_lon=(LON,),
        parameters=dict(c.parameters,allow_training=True,prior_resources=resources,
                       verified_station_target=station_target_from_dataset(g1,v)))
    return cx,g1,anchor,h

def test_live_native_grid_changes_new_station_gap_without_changed_application_observations():
    c,gauge,anchor,older=specimen();v=c.variable
    base=run(c,graph(*NODES))
    out=base.data.dataset
    fit=next(t["outputs"]["field"]["metadata"]["report"] for t in base.report["trace"] if t["operation"]==B)
    now=c.sources[0].dataset.copy(deep=True);now[v].values[5,1,1]+=1.81
    adjusted=run(replace(c,sources=(EcoDataBundle(now),*c.sources[1:])),graph(*NODES)).data.dataset
    sources=c.parameters["prior_resources"]
    h=sources["training_reference"].copy(deep=True);h[v].values+=.4
    next_=run(replace(c,parameters=dict(c.parameters,prior_resources=dict(sources,training_reference=h))),graph(*NODES)).data.dataset
    mask=np.isnan(gauge[v].values)
    a=float(abs(adjusted[v]-out[v]).max());b=float(abs(next_[v]-out[v]).max())
    assert a>.8 and b>.25 and mask.sum()==3 and np.isfinite(out[v]).all()
    assert fit["historical_replay"]["actual_earlier_detail_replay"] and fit["training_pairs"]==100
    assert fit["historical_replay"]["application_targets_used_for_fitting"] is False
    for rs in (out,adjusted,next_):
        np.testing.assert_array_equal(rs[v].values[~mask],gauge[v].values[~mask])
        np.testing.assert_array_equal(rs.time_bounds,gauge.time_bounds)
        np.testing.assert_array_equal(rs[v+"__recovered"].astype(bool),mask)
        assert rs[v].attrs["source_role"]=="mixed_station_observations_and_model_estimates"
    file,_=artifact(out,"native-detail-station-ratio-NONCOUNT.nc",v);_,payload=file
    with xr.open_dataset(BytesIO(payload)) as nc:
        np.testing.assert_array_equal(nc[v],out[v])
        np.testing.assert_array_equal(nc[v+"__recovered"].astype(bool),mask)
        np.testing.assert_array_equal(nc.time_bounds,gauge.time_bounds)
        assert nc[v].attrs["source_role"]=="mixed_station_observations_and_model_estimates"
    if (fname:=os.getenv("B54_039_PREVIEW_NETCDF")):
        Path(fname).write_bytes(payload)
    print("native_gauge_positive "+json.dumps(dict(A_only=a,independent_earlier_B_only=b,actual_new_gaps=int(mask.sum()),
          earliest_same_replayed_days=100,NC=True,NC_sha256=hashlib.sha256(payload).hexdigest())))

@pytest.mark.parametrize("fault,reason",[
  ("held","split=train"),("wrong_site","same station"),("forged_site","same original surveyed"),
  ("bad_support","true fixed original"),("stale_identity","explicitly match"),("precalibrated","adjusted/detached"),
  ("bad_area","coarse observed"),("wrong_clock","UTC"),("validation","not a validation"),
  ("future_declared_fit","Declared training end"),("acceptance_window","not a validation")
])
def test_live_scope_refuses_scoring_or_untethered_older_inputs(fault,reason):
    c,g,_,_=specimen();p=dict(c.parameters);rs=dict(p["prior_resources"]);p["prior_resources"]=rs
    if fault=="held": rs["training_reference"]=rs["training_reference"].assign_attrs(split="holdout")
    if fault=="wrong_site":
        rs["training_reference"]=rs["training_reference"].assign_coords(lat=[LAT+.02])
    if fault=="forged_site":p["verified_station_target"]=dict(p["verified_station_target"],source_id="different instrument")
    if fault=="bad_support":
        del rs["historical_simulation"]["lon_native_bounds"]
    if fault=="stale_identity":
        rs["detail_historical_visible"]=rs["detail_historical_visible"].assign_attrs(source_id="unmatched historical")
    if fault=="precalibrated":
        rs["historical_simulation"]=rs["historical_simulation"].assign_attrs(fusion_method="stale upstream")
    if fault=="bad_area":rs["detail_historical_coarse"][c.variable].values[:]+=.1
    if fault=="wrong_clock":rs["detail_historical_peer"].time.attrs["timezone"]="non-UTC"
    if fault=="validation": c=replace(c,validation_reference=g[c.variable],validation_role="independent_validation")
    if fault=="future_declared_fit":
        rs["detail_historical_peer"]=rs["detail_historical_peer"].assign_attrs(training_end="2025-03-01")
    if fault=="acceptance_window":p["_workflow_calendar_window"]=("2025-02-18","2025-02-28",None)
    with pytest.raises(ValueError,match=reason):
        run(replace(c,parameters=p),graph(*NODES))
