"""Actual linear donors and native sample maxima are different live RF features."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,run
from test_batch024_prior_exact_spatial import backend_report
from test_batch027_affine_and_eqm_physical_routes import VAR
from test_batch057_actual_nearest_joint_forest import witness
from test_batch058_actual_native_spatial_rf import sample,JO
from ecodata.algorithms.rf_native_spatial_predictors import PROOF

A=("A","temporal.raster_linear",["source:0"],{})
B=("B","fusion.station_rf_background",["A"],{})
MAX="spatial.xarray_max"
FULL=graph(A,B)

def setup():
    c,d,o,t=witness()
    return replace(c,auxiliaries=(),parameters={k:x for k,x in c.parameters.items() if k!="feature_groups"}),d,o,t

def test_background_rf_both_exact_A_brackets_and_independent_B_fit_change_output():
    c,m,o,time=setup()
    z=run(c,FULL);ds=z.data.dataset
    proof=backend_report(z,B[1])
    r=proof["actual_background_true_original_linear_UTC_bracket"]
    assert proof["actual_upstream_background_model"]==A[1] and proof["separate_original_measurements"]
    assert tuple(np.datetime64(r[q]) for q in ("left","right"))==tuple(m.time.values[4:6])
    assert r["right_weight"]==pytest.approx(17/60)
    # This is a real value-dependency test in the public registered graph:
    # only the original donor frame is changed, not B geometry or true gauges.
    for k in (4,5):
        q=m.copy(deep=True);q[VAR].values[k,2:5,1:4]+=5.91
        result=run(replace(c,sources=(EcoDataBundle(q),)),FULL).data.dataset
        assert float(abs(result[VAR]-ds[VAR]).max())>.35
    current=o.copy(deep=True);current.loc[4:16,"value"]+=.79
    b=run(replace(c,observations=current),FULL).data.dataset
    assert float(abs(b[VAR]-ds[VAR]).max())>.25
    [f,_]=artifact(ds,"verified-background-rf-two-actual-UTC-donors.nc",VAR)
    with xr.open_dataset(BytesIO(f[1])) as stored:
        np.testing.assert_array_equal(stored[VAR],ds[VAR])
        assert stored.time.values==time and stored.time.ndim==0
        assert stored.rf_background_native_linear_left_donor_utc.values==m.time.values[4]
        assert stored.rf_background_native_linear_right_donor_utc.values==m.time.values[5]
        assert stored.rf_background_native_linear_right_weight.values==pytest.approx(17/60)

@pytest.mark.parametrize("fault,why",[
    ("held-data","protected"),("held-rows","protected"),("future","endpoint extrapolation"),
    ("missing","finite original anchors"),("shifted-measured","exact-UTC"),("source-as-station","separate exact-UTC"),
    ("substitute","cannot be substituted"),("fake-interval","native instantaneous UTC"),
])
def test_background_linear_never_replaces_live_scientific_inputs(fault,why):
    c,d,o,t=setup();p=dict(c.parameters)
    if fault=="held-data":d=d.assign_attrs(partition="acceptance")
    if fault=="held-rows":d=d.assign_coords(split=("time",["holdout"]+["development"]*(len(d.time)-1)))
    if fault=="future":p["raster_target_times"]=[str(d.time.values[-1]+np.timedelta64(9,"h"))]
    if fault=="missing":d[VAR].values[4,2,2]=np.nan
    if fault=="shifted-measured":o=o.assign(time=o.time+pd.Timedelta(minutes=21))
    if fault=="source-as-station":o.attrs["source_id"]=d.attrs["source_id"]
    if fault=="substitute":p["feature_groups"]={"background":["ordinary_unrelated_value"]}
    if fault=="fake-interval":
        d[VAR].attrs["temporal_semantics"]="interval_mean"
        d["time_bounds"]=(("time","bnds"),np.column_stack((d.time,d.time+np.timedelta64(1,"h"))))
        d.time.attrs["bounds"]="time_bounds"
    with pytest.raises(ValueError,match=why):
        run(replace(c,sources=(EcoDataBundle(d),),observations=o,parameters=p),FULL)

def test_joint_rf_maximum_uses_actual_whole_native_sample_and_not_area():
    c,d,o,_,b=sample("spatial.xarray_median",JO);v=c.variable
    a=("A",MAX,["source:0"],{})
    raw=run(c,graph(a)).data.dataset
    np.testing.assert_array_equal(raw[v],d[v].values.reshape(4,2,4,2).max(axis=(1,3)))
    result=run(c,graph(a,b));ds=result.data.dataset
    p=backend_report(result,MAX)[PROOF]
    assert p["sample_statistic"]=="max" and p["actual_observed_area"] is False
    assert backend_report(result,JO)["model_feature_parent"]==MAX
    expect=d.copy(deep=True);expect[v].values[2:6,1:5]+=7.43
    movement=run(replace(c,sources=(EcoDataBundle(expect),)),graph(a,b)).data.dataset
    other=o.copy(deep=True);other.loc[5:15,"value"]+=.81
    measure=run(replace(c,observations=other),graph(a,b)).data.dataset
    assert float(abs(movement[v]-ds[v]).max())>.04 and float(abs(measure[v]-ds[v]).max())>.07
    f,_=artifact(ds,"actual-native-max-sample-not-area.nc",v)
    with xr.open_dataset(BytesIO(f[1])) as out:
        np.testing.assert_array_equal(out[v],ds[v]);assert out.time.values==d.time.values
        assert out[v].attrs["spatial_semantics"]=="grid_estimate"

@pytest.mark.parametrize("fault",["wrong-geometry-identity","wrong-model-support","holdout","actual-other-B-UTC"])
def test_maximum_scope_refuses_model_support_and_distinct_B_date(fault):
    c,d,o,_,b=sample("spatial.xarray_median",JO)
    if fault=="wrong-geometry-identity":
        c=replace(c,parameters={**c.parameters,"target_grid":c.parameters["target_grid"].assign_attrs(source_id=d.attrs["source_id"])})
    if fault=="wrong-model-support":d[c.variable].attrs["spatial_semantics"]="cell_mean"
    if fault=="holdout":d=d.assign_attrs(split="holdout")
    if fault=="actual-other-B-UTC":o=o.assign(time=o.time+pd.Timedelta(minutes=19))
    with pytest.raises(ValueError,match="RF|observation"):
        run(replace(c,sources=(EcoDataBundle(d),),observations=o),graph(("A",MAX,["source:0"],{}),b))
