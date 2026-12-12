"""Exact native daily-origin Extreme edge witnesses; all values synthetic."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import xarray as xr

from test_batch025_extreme_preserve_roles_and_real_fallback import station,data,node,E,W,SID,GAUGE,V,REG,PIPE,SPAN,arrays,perturb
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.station_series import station_target_from_dataset
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact

NEAR="reconstruction.daily_nearest"
FFILL="reconstruction.daily_ffill"
LINEAR="reconstruction.daily_linear"
A_HOLES=(25,79,175)
H_HOLES=(55,281,701)

def rate(ds):
    ds=ds.copy(deep=True)
    duration=(ds.time_bounds.values[:,1]-ds.time_bounds.values[:,0])/np.timedelta64(1,"D")
    ds[V].values=ds[V].values/duration
    ds[V].attrs.update(units="mm/day",temporal_semantics="accumulation",
          physical_definition="same-day precipitation accumulation as day-normalized rate")
    return ds

def gaps(base,holes):
    ds=base.copy(deep=True)
    # A realistic trace with the audited local dry dates prescribed from the
    # shared rain scenario: actual native reported values bound isolated field
    # telemetry/simulation outages. No recovered gauge measurements.
    for i,n in enumerate(holes):
        ds[V].values[n-1:n+2]=[.6+.27*i,np.nan,1.35+.2*i]
    return ds

def node_e(parents,**kwargs):
    return node("tail",E,parents,cluster_thresh="4 mm/day",q_thresh=.8,frac=.3,power=1,nquantiles=10,**kwargs)

def build(*,has_gaps=True,wet=False,gauge_outage=False):
    app,hist,obs,peer=map(rate,data())
    if has_gaps:
        app,hist=gaps(app,A_HOLES),gaps(hist,H_HOLES)
    if wet:hist[V].values[H_HOLES[0]-1]=5.3
    if gauge_outage:obs[V].values[H_HOLES[0]]=np.nan
    target=station_target_from_dataset(obs,V)
    params=dict(prior_resources={"training_reference":obs,"historical_simulation":hist},
                verified_station_target=target)
    initial=AlgorithmContext((EcoDataBundle(app),),V,"continuous",
        model_constraints=dict(unit="mm/day",nonnegative=True),parameters=params)
    return initial,app,hist,obs,peer

def run(c,nodes):
    return PIPE.run_graph(c,dict(nodes=nodes,output=nodes[-1]["id"]),auto_bridge=False,allow_method_replanning=False)

def bound(c,hist,obs):
    return replace(c,parameters={**c.parameters,
        "training_reference":arrays(obs),"historical_simulation":arrays(hist),
        "calibration_source_id":SID})

def closure(ds,baseline):
    file,_=artifact(ds,"batch026-extreme-exact-daily-forecast.nc",V)
    from hashlib import sha256
    with xr.open_dataset(BytesIO(file[1])) as reopened:
        np.testing.assert_array_equal(reopened[V],ds[V])
        np.testing.assert_array_equal(reopened.time_bounds,baseline.time_bounds)
        assert reopened[V].attrs["spatial_semantics"]=="point" and reopened[V].attrs["units"]=="mm/day"
        assert reopened[V].attrs["temporal_semantics"]=="accumulation" and reopened.time.attrs["bounds"]=="time_bounds"
        assert np.isfinite(reopened[V]).all() and reopened[V].min()>=0.
        if "precipitation__recovered" in ds:
            np.testing.assert_array_equal(reopened.precipitation__recovered,ds.precipitation__recovered)
        return sha256(reopened[V].values.tobytes()).hexdigest()

def audit(direction,method):
    c,app,hist,obs,_=build()
    a=node("recover",method,["source:0"],max_gap_days=1)
    b=node_e(["recover"],replay_training_prefix=True)
    rawchild=run(c,[a]).data.dataset
    exact=run(c,[a,b])
    out=exact.data.dataset
    receipt=exact.report["resource_preparation"]["prior_graph_replay"]
    assert receipt["operations"]==[method] and receipt["training_records"]==SPAN
    name=method.split(".")[-1]+"_extreme"
    assert receipt[name]["modeled_not_observed"] and receipt[name]["independent_measurements_unmodified"]
    assert receipt[name]["reconstructed_days_do_not_bridge_wet_clusters"]
    assert receipt["used_application_values_for_fitting"] is False
    assert receipt["observed_source_id"]==GAUGE and receipt["historical_source_id"]==SID
    changed=perturb(app,A_HOLES[0]-1,.42)
    a_only=run(replace(c,sources=(EcoDataBundle(changed),)),[a,b]).data.dataset
    raw_shift=run(replace(c,sources=(EcoDataBundle(changed),)),[a]).data.dataset
    hchg=perturb(hist,H_HOLES[0]-1,.41)
    hist_only=run(replace(c,parameters={**c.parameters,"prior_resources":{
        "training_reference":obs,"historical_simulation":hchg}}),[a,b]).data.dataset
    count_a=receipt[name]["application_recovered_count"]
    count_h=receipt[name]["historical_recovered_count"]
    assert count_a==len(A_HOLES) and count_h==len(H_HOLES)
    assert out[V].attrs["source_role"]=="model_estimate"
    assert set(np.flatnonzero(out.precipitation__recovered))==set(A_HOLES)
    target_effect=abs(float((a_only[V]-out[V]).isel(time=A_HOLES[0])))
    assert target_effect>.05
    return dict(case=direction,full_n=out[V].size,app_original_gaps=count_a,earlier_original_gaps=count_h,
       app_donor_moves_actual_A_imputation=float((raw_shift[V]-rawchild[V]).isel(time=A_HOLES[0])),
       app_donor_moves_B_at_recovered_day=target_effect,history_only_max=float(abs(hist_only[V]-out[V]).max()),
       earlier_gauge_observations_unchanged=True,readback_sha256=closure(out,app))


import pytest

@pytest.fixture(autouse=True)
def xsdba_installed():
    if REG.get(E).spec.status != "available":
        pytest.skip("Actual xsdba install required")

@pytest.mark.parametrize("index,method",[(3,NEAR),(7,FFILL)])
def test_real_native_recovery_then_extreme_uses_the_estimate_not_a_gauge(index,method):
    result=audit(index,method)
    assert result["app_donor_moves_B_at_recovered_day"]==pytest.approx(.42,abs=1e-11)
    assert result["full_n"]==390 and result["app_original_gaps"]==result["earlier_original_gaps"]==3

@pytest.mark.parametrize("method",[NEAR,FFILL])
def test_daily_extreme_denies_entering_reconstructed_wet_clusters_and_absent_replay(method):
    a=node("recover",method,["source:0"],max_gap_days=1)
    c,_,h,obs,_=build(wet=True)
    with pytest.raises(ValueError,match="create or bridge wet clusters"):
        run(c,[a,node_e(["recover"],replay_training_prefix=True)])
    plain,_,raw_recent,reference,_=build()
    with pytest.raises(ValueError,match="actual same-prefix earlier replay"):
        run(bound(plain,raw_recent,reference),[a,node_e(["recover"])])
    missing,_,_,_,_=build(gauge_outage=True)
    with pytest.raises(ValueError,match="Independent gauge observations must be complete"):
        run(missing,[a,node_e(["recover"],replay_training_prefix=True)])

def test_extreme_cannot_calibrate_weighted_field_without_exact_two_source_history():
    c,app,hist,obs,peer=build(has_gaps=False)
    w=node("weights",W,["source:0","source:1"],primary_index=0,primary_share=.7)
    p={**c.parameters,"historical_simulation":arrays(hist),"training_reference":arrays(obs)}
    mixed=replace(c,sources=(EcoDataBundle(app),EcoDataBundle(peer)),parameters=p)
    with pytest.raises(ValueError,match="actual weighted source contributors"):
        run(mixed,[w,node_e(["weights"])])

@pytest.mark.parametrize("method",[NEAR,LINEAR])
def test_finite_verified_extreme_is_not_a_new_daily_repair(method):
    c,app,hist,obs,_=build(has_gaps=False)
    e=node_e(["source:0"])
    baseline=run(bound(c,hist,obs),[e]).data.dataset
    with pytest.raises(DAGError) as denied:
        run(bound(c,hist,obs),[e,node("later",method,["tail"])])
    assert denied.value.details["kind"]=="no_new_information"
    assert float(abs(baseline[V]-app[V]).max())>3
    closure(baseline,app)
