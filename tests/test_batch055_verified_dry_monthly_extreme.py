"""Strictly earlier same monthly source and dry-only gaps for real native Extreme."""
from dataclasses import replace
import json

import numpy as np
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.algorithms.dag import DAGError
from test_batch021_history_output_directions import graph,run,netcdf
from test_batch026_extreme_native_daily_history import build,bound,rate,node_e,closure
from test_batch025_extreme_preserve_roles_and_real_fallback import station

M="reconstruction.daily_month_mean"; E="bias.xsdba_extreme"
def change(c,d):
    return replace(c,sources=(EcoDataBundle(d),*c.sources[1:]))

def log(**kwargs):
    print(json.dumps(kwargs,sort_keys=True),flush=True)

def oldest(site,sid,base=1.43):
    raw=station(base+.12*np.sin(.11*np.arange(365)),"2018-01-01","earliest-independent-native-climate-gauge-B55",
                role="measured",split="train")
    raw=rate(raw)
    assert float(raw.lat)==float(site.lat) and float(raw.lon)==float(site.lon)
    st=xr.Dataset(dict(month_mean=raw.precipitation.groupby("time.month").mean()),attrs=dict(
      calibration_source_id=sid,retained_entity_id=site.attrs["station_id"],training_end=str(raw.time.values[-1]),unit="mm/day"))
    return raw,st

def monthly_extreme_case(*,wet=False):
    c,app,hist,obs,_=build(wet=wet)
    sid=app.attrs["source_id"]; earliest,_=oldest(app,sid)
    def attach(ds,role):
        return ds.assign_attrs(ecodata_resource_role=role,ecodata_resource_for=sid,ecodata_resource_variable=c.variable)
    files=dict(monthly_climate_reference=attach(earliest,"monthly_climate_reference"),
        historical_simulation=attach(hist,"historical_simulation"),training_reference=attach(obs,"training_reference"))
    return replace(c,parameters=dict(c.parameters,prior_resources=files)),app,hist,obs,earliest

def tail_nodes():
    return (("A",M,["source:0"],{}),("B",E,["A"],node_e(["A"])["parameters"]))

def test_008_actual_earliest_climate_and_true_same_replay_before_native_extreme():
    c,raw,h,obs,earlier=monthly_extreme_case();a,b=tail_nodes();v=c.variable
    result=run(c,graph(a,b));base=result.data.dataset
    receipt=result.report["resource_preparation"]["native_monthly_extreme"]
    assert receipt["operations"]==[M] and receipt["training_records"]==len(h.time)
    assert receipt["separate_earliest_measured_climate"] and receipt["reconstructed_days_do_not_bridge_wet_clusters"]
    assert receipt["used_application_values_for_fitting"] is False
    assert len(h.time)==1460 and len(raw.time)==390 and len(earlier.time)==365
    assert earlier.time_bounds.values[-1,1]<h.time.values[0]<h.time_bounds.values[-1,1]<raw.time.values[0]
    _,state=oldest(raw,raw.attrs["source_id"])
    manual=replace(c,parameters=dict(c.parameters,fitted_state=state))
    front=run(manual,graph(("A",M,["source:0"],dict(max_gap_days=1)))).data.dataset
    native_gap=np.isnan(raw[v].values);assert native_gap.sum()==3
    np.testing.assert_array_equal(base[v+"__recovered"].astype(bool),native_gap)
    actual_delta=np.abs(base[v].values-front[v].values)
    candidates=np.flatnonzero((front[v].values>7) & (actual_delta>.1))
    assert len(candidates)
    idx=int(candidates[np.argmax(actual_delta[candidates])])
    modified=raw.copy(deep=True);modified[v].values[idx]+=.72
    next_a=run(change(c,modified),graph(a,b)).data.dataset
    effect=float(abs(next_a[v]-base[v]).values[idx]);assert effect>.3
    held=raw.copy(deep=True);held[v].values[idx]+=.72
    just_a=run(change(manual,held),graph(("A",M,["source:0"],dict(max_gap_days=1)))).data.dataset
    assert float(abs(next_a[v]-just_a[v]).values[idx])>.1
    alt=c.parameters["prior_resources"]["training_reference"].copy(deep=True)
    alt[v].values[alt[v].values>5.]+=.56
    more=run(replace(c,parameters=dict(c.parameters,prior_resources=dict(c.parameters["prior_resources"],training_reference=alt))),graph(a,b)).data.dataset
    b_only=float(abs(more[v]-base[v]).max());assert b_only>.1
    sha=closure(base,raw)
    log(case=8,verdict="N",actual_separate_earliest_climate_days=len(earlier.time),
       true_same_method_replayed_earlier_native_days=len(h.time),actual_a_true_recovered_dry_days=3,
       A_only_effect_on_new_corrected_wet_B_mm_day=effect,independent_earlier_B_only_mm_day=b_only,
       verified_application_native_period_not_for_fit=True,NC=True,NC_sha=sha)

@pytest.mark.parametrize("why,expected",[
    ("raw-pair-only","separate earliest"),("wet-neighbor","bridge wet clusters"),
    ("held-climate","Protected"),("same-gauge","separate measured")])
def test_008_never_makes_tails_from_held_stale_or_wet_bridging_climate(why,expected):
    c,_,_,_,_=monthly_extreme_case(wet=why=="wet-neighbor");files=dict(c.parameters["prior_resources"])
    if why=="raw-pair-only":files.pop("monthly_climate_reference")
    if why=="held-climate":files["monthly_climate_reference"]=files["monthly_climate_reference"].assign_attrs(split="holdout")
    if why=="same-gauge":files["monthly_climate_reference"]=files["monthly_climate_reference"].assign_attrs(source_id=files["training_reference"].attrs["source_id"])
    with pytest.raises(ValueError,match=expected):
        run(replace(c,parameters=dict(c.parameters,prior_resources=files)),graph(*tail_nodes()))


def test_008_selector_cannot_bypass_actual_earlier_monthly_replay_with_prefitted_arrays():
    c,raw,hist,obs,_=monthly_extreme_case()
    _,state=oldest(raw,raw.attrs["source_id"])
    c=bound(c,hist,obs)
    c=replace(c,parameters=dict(c.parameters,fitted_state=state))
    a,b=tail_nodes()
    selector=("subset","bridge.select_time",["A"],dict(timestamps=list(map(str,raw.time.values[:-10]))))
    rebound=("B",b[1],["subset"],b[3])
    with pytest.raises(ValueError,match="processed arrays cannot bypass"):
        run(c,graph(a,selector,rebound))
