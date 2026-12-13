"""Independently runnable complete calibrations are not automatically composable."""
from dataclasses import replace
from io import BytesIO
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.station_series import station_target_from_dataset
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.field_workflows import selected_result, verify
from test_batch021_history_output_directions import run,graph,netcdf,VAR
from test_batch011_unit_affine_daily_dqm import dqm_fixture
from test_batch010_station_ratio_and_daily_scaling import daily_scaling_context
from test_remediation50_station_gap_chain import fixture

AFFINE="bias.prior_series_affine"
DQM="bias.xsdba_dqm"
RATIO="bias.prior_series_ratio"
MONTHLY="bias.prior_series_monthly_ratio"
FUSE="fusion.station_grid_affine"
V="precip"


def old_fit(app,name,method,*,alt=False):
    """Fit actual prior daily simulations to independent earlier measured controls."""
    n=366 if alt else 365
    clock=pd.date_range("2020-01-01" if alt else "2019-01-01",periods=n)
    assert clock[-1].to_datetime64()<app.time.values[0]
    sims=3.7+np.arange(n)*.017+.5*np.sin(np.arange(n)*.2)
    if method==AFFINE:
        truth=1.41*sims+1.7+.03*np.cos(np.arange(n)*.13)
        ax,bx=np.polyfit(sims,truth,1)
        state=dict(affine_slope=xr.DataArray(ax),affine_intercept=xr.DataArray(bx))
    elif method==RATIO:
        truth=1.23*sims+.05*np.cos(np.arange(n)*.19)
        state=dict(mean_ratio=xr.DataArray(truth.sum()/sims.sum()))
    else:
        truth=(1.04+.037*clock.month.to_numpy())*sims+.026*np.cos(np.arange(n)*.11)
        factors=[truth[clock.month==m].sum()/sims[clock.month==m].sum() for m in range(1,13)]
        state=dict(monthly_ratio=("month",factors))
    return xr.Dataset(state,coords=dict(month=np.arange(1,13)) if method==MONTHLY else {},
              attrs=dict(calibration_source_id=app.attrs["source_id"],retained_entity_id=app.attrs.get("entity_id",""),
                         training_end=str(clock[-1]),unit=app[name].attrs["units"]))


def with_state(dataset_or_bundle,name,state):
    src=dataset_or_bundle if isinstance(dataset_or_bundle,EcoDataBundle) else EcoDataBundle(dataset_or_bundle)
    return AlgorithmContext((src,),name,"continuous",parameters=dict(fitted_state=state))


def one(method):
    return (("b",method,["source:0"],{}),)


def check_independent(B,raw,name,state):
    run_result=run(with_state(raw,name,state),graph(*one(B)))
    adjusted=run_result.data.dataset
    good=np.isfinite(raw[name].values)
    assert np.any(good) and np.isfinite(adjusted[name].values[good]).all()
    strong=float(np.max(abs(adjusted[name].values[good]-raw[name].values[good])))
    assert strong>.3
    netcdf(adjusted,name)
    return strong


@pytest.mark.parametrize("alt",[False,True])
def test_01069_dqm_model_and_standalone_affine_work_but_no_stale_same_model_refit(alt):
    app,hist,gauge,held=dqm_fixture()
    if alt:
        for x in (app,hist,gauge):
            x[VAR].values[:]*=1.14
            x[VAR].values[:]+=.22
    t=np.arange(len(hist.time),dtype=float)
    hist[VAR].values[:,0,0]=12.+3*np.sin(t*.13)+.8*np.cos(t*.037)+.013*t +(.51 if alt else 0.)
    params=dict(training_reference=gauge[VAR].assign_attrs(split="train"),
                historical_simulation=hist[VAR].assign_attrs(split="train"),
                verified_station_target=station_target_from_dataset(gauge,VAR))
    context=replace(daily_scaling_context(app,hist,gauge),parameters=params)
    a=("a",DQM,["source:0"],dict(nquantiles=10,adjustment_kind="+"))
    actual=run(context,graph(a)).data
    assert actual.dataset.attrs["bias_adjustment_applied"]==DQM
    assert np.any(abs(actual.dataset[VAR]-app[VAR])>.3)
    netcdf(actual.dataset,VAR)
    state=old_fit(app,VAR,AFFINE,alt=alt)
    delta=check_independent(AFFINE,app,VAR,state)
    whole=replace(context,parameters=dict(params,fitted_state=state))
    with pytest.raises(ValueError,match="Already calibrated distribution has no matching training pair|second bias correction"):
        run(whole,graph(a,("b",AFFINE,["a"],{})))
    print(json.dumps(dict(original_id="01-069",alternate=alt,dqm_730_pre_application=True,standalone_B_max=delta,
        B_refused_dqm_output=True,NC=True)))


@pytest.mark.parametrize("alt",[False,True])
def test_02004_both_states_owner_bound_and_strictly_earlier_same_target_stacking_refused(alt):
    app,*_=dqm_fixture()
    app[VAR].values[:]=app[VAR].interpolate_na("time").values
    af=old_fit(app,VAR,AFFINE,alt=alt)
    mon=old_fit(app,VAR,MONTHLY,alt=not alt)
    combo=xr.merge([af,mon],combine_attrs="override")
    combo.attrs["training_end"]=max(af.attrs["training_end"],mon.attrs["training_end"])
    a=("a",AFFINE,["source:0"],{})
    ctx=with_state(app,VAR,combo)
    A=run(ctx,graph(a)).data.dataset
    assert A.attrs["calibration_signature"]=="prior_series_affine"
    netcdf(A,VAR)
    delta=check_independent(MONTHLY,app,VAR,mon)
    with pytest.raises(ValueError,match="Already calibrated distribution has no matching training pair|second bias correction"):
        run(ctx,graph(a,("b",MONTHLY,["a"],{})))
    print(json.dumps(dict(original_id="02-004",alternate=alt,A_and_B_fit=365+366,standalone_B_max=delta,
                          B_refused_adjusted_input=True,NC=True)))


@pytest.mark.parametrize("B,ident",[(MONTHLY,"01-072"),(RATIO,"02-034")])
@pytest.mark.parametrize("alt",[False,True])
def test_station_affine_preserves_original_measured_values_that_a_second_bias_would_change(tmp_path,B,ident,alt):
    # Reuse fresh native desktop inputs, but start the graph at the original
    # grid. No patched artifact or existing station fill is called a sensor.
    scan,row,original,_=fixture(tmp_path/"desktop",FUSE,alt=alt,mode="no-op")
    row["graph"]["nodes"]=row["graph"]["nodes"][:1]
    row["graph"]["nodes"][0]["algorithm"]=FUSE
    row["graph"]["output"]="a"
    verify(scan,[row]);assert row["field_trial_passed"],row["field_trials"]
    report=selected_result(scan,row)
    with xr.open_dataset(BytesIO(report["files"][0][1])) as nc:
        A=nc.load()
    truth=original[V].values[:,0,0]
    measured=np.flatnonzero(np.isfinite(truth))
    np.testing.assert_array_equal(A[V].values[measured,0,0],truth[measured])
    assert bool(np.isfinite(A[V]).all()) and A.attrs["calibration_signature"]=="station_grid_prior_affine"
    state=old_fit(original,V,B,alt=alt)
    assert state.attrs["calibration_source_id"]==A.attrs["source_id"]
    delta=check_independent(B,original,V,state)
    with pytest.raises(ValueError,match="Already calibrated distribution has no matching training pair|second bias correction"):
        run(with_state(A,V,state),graph(*one(B)))
    print(json.dumps(dict(original_id=ident,alternate=alt,measured_days_protected=measured.size,three_actual_gaps_filled=True,
        B_if_unchecked_changes_measured_max=delta,B_rejected_A=True,NC=True)))
