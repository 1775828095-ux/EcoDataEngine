"""Live native station RF instants have true causal interpolation brackets."""
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch024_prior_exact_spatial import backend_report
from test_batch047_root_physical_pairs import VAR,log
from test_batch048_exact_background_rf_edk import RA,inputs
from test_batch048_followup_multiepoch_joint_rf_visible import scene
from test_batch050_joint_rf_and_detail_sample_statistics import JOINT,setup as joint
from test_batch050_verified_detail_targets_and_background_noops import A,detail_setup,scope
from ecodata.core.schemas import EcoDataBundle


@pytest.mark.parametrize("case,group,op",[(19,"background","temporal.semantic"),(37,"joint","temporal.raster_linear"),
                                          (49,"background","temporal.raster_linear")])
def test_true_earlier_and_later_same_UTC_station_fits_are_used(case,group,op):
    c,_,anchors,ask=scene()
    act="fusion.station_rf_"+group
    n=("RF",act,["source:0"],{})
    if op=="temporal.semantic":
        downstream=dict(target_time_frequency="30min")
        used=pd.date_range(anchors[0].ceil("30min"),anchors[-1].floor("30min"),freq="30min")
    else:
        downstream={}
        used=ask
    c=replace(c,sources=(c.sources[0],),parameters={**c.parameters,"feature_groups":{group:["relative_humidity","wind_speed"]}})
    b=("aligned",op,[n[0]],downstream)
    fit=run(c,graph(n,b))
    ds=fit.data.dataset
    actual=backend_report(fit,act)
    assert actual[f"actual_{group}_RF_train_cohort_sizes"]==[36]*3
    tested=[]
    for i, label in enumerate(anchors):
        raw=c.sources[0].dataset.isel(time=i,drop=False)
        rr=c.observations.loc[c.observations.time==label].copy()
        aux=(c.auxiliaries[0].isel(time=i,drop=False),)
        one=replace(c,sources=(EcoDataBundle(raw),),observations=rr,auxiliaries=aux)
        tested.append(run(one,graph(n)).data.dataset[[c.variable]])
    native=xr.concat(tested,dim="time")
    oracle=native[c.variable].interp(time=used)
    np.testing.assert_allclose(ds[c.variable],oracle,rtol=0,atol=1e-9)
    np.testing.assert_array_equal(ds.time,used)
    assert ds[c.variable].attrs["source_role"]=="model_estimate"
    assert ds[c.variable].attrs["spatial_semantics"]=="grid_estimate"
    for axis in ("lat","lon"):
        np.testing.assert_array_equal(ds[axis+"_bounds"],c.sources[0].dataset[axis+"_bounds"])
    altered=c.observations.copy(deep=True)
    altered.loc[(altered.time==anchors[1])&(altered.latitude>30.25),"value"]+=1.13
    diag=run(replace(c,observations=altered),graph(n,b)).data.dataset
    changed=float(abs(diag[c.variable]-ds[c.variable]).max())
    assert changed>.45
    family=f"{group}_rf_semantic_" if op=="temporal.semantic" else "native_rf_linear_"
    label="original_utc" if op=="temporal.semantic" else "UTC"
    for side in ("left","right"):
        assert np.isin(ds[f"{family}{side}_{label}"],anchors).all()
    held=altered.copy(deep=True);held.loc[held.index[0],"split"]="holdout"
    with pytest.raises(ValueError,match="train-only"):
        run(replace(c,observations=held),graph(n,b))
    with pytest.raises(ValueError,match="original measured UTC"):
        run(replace(c,observations=altered.assign(time=altered.time+pd.Timedelta(minutes=19))),graph(n,b))
    if op=="temporal.raster_linear":
        outside=replace(c,parameters={**c.parameters,"raster_target_times":[str(anchors[0]-pd.Timedelta("12min"))]})
        with pytest.raises(ValueError,match="bracketed UTC"):
            run(outside,graph(n,b))
        shifted=replace(c,parameters={**c.parameters,"raster_target_times":[str(ask[0])+"+08:00"]})
        with pytest.raises(ValueError,match="bracketed UTC"):
            run(shifted,graph(n,b))
    else:
        with pytest.raises(ValueError,match="5 minute"):
            run(c,graph(n,(b[0],b[1],b[2],dict(target_time_frequency="1ns"))))
    netcdf(ds,c.variable)
    log(case=case,RF_family=group,A_only_ug_m3=changed,actual_original_frames=3,output_frames=len(used),NC=True)


@pytest.mark.parametrize("case,operation",[(7,"baseline.temporal_nearest"),(50,"reconstruction.grid_gap_nearest")])
def test_no_repeat_only_for_live_detail_original_complete_grid(case,operation):
    c,d,t=detail_setup()
    a=run(c,graph(A)).data.dataset
    b=("nearest",operation,[A[0]],{"grid_gap_recovery":True} if case==50 else {})
    pf=scope(c,A,b)["no_operation"]
    assert pf["retained_values"]==216 and pf["executed"] is False
    reason="EXACT_DETAIL_NATIVE_RASTER_COMPLETE_BEFORE_NEAREST_GAP" if case==50 else "EXACT_NATIVE_HOURLY_GRID_COMPLETE"
    assert pf["reason_code"]==reason
    d=d.copy(deep=True);d[VAR].values[2,2,2]=np.nan
    bound=replace(c,sources=(EcoDataBundle(d),))
    y=run(bound,graph((b[0],b[1],["source:0"],b[3]))).data.dataset
    assert np.isfinite(y[VAR]).all()
    np.testing.assert_array_equal(t,y.time)
    assert abs(float(y[VAR].values[2,2,2]))>250
    if case==50:
        shifted=replace(c,parameters={**c.parameters,"raster_target_times":[str(t[0]+np.timedelta64(7,"m"))]})
        assert "no_operation" not in scope(shifted,A,b)
    netcdf(y,VAR);netcdf(a,VAR)
    log(case=case,actual_retained=216,independent_original_hole_repaired=True,NC=True)


def test_031_only_actual_nonnegative_background_rf_skips_same_destination():
    c,raw,_,_=inputs()
    q=replace(c,model_constraints={**c.model_constraints,"nonnegative":True})
    a=run(q,graph(RA)).data.dataset
    b=("sign","raster_task.nonnegative",[RA[0]],{})
    s=scope(q,RA,b).get("no_operation")
    assert s and s["retained_values"]==36 and s["executed"] is False
    moved=replace(q,parameters={**q.parameters,"raster_target_times":[str(a.time.values+np.timedelta64(17,"m"))]})
    with pytest.raises(ValueError,match="actual|UTC|requested"):
        run(moved,graph(RA,b))
    ds=raw.copy(deep=True)
    ds[c.variable].values[2,2]=-.5
    ct=replace(q,sources=(EcoDataBundle(ds),))
    clamped=run(ct,graph((b[0],b[1],["source:0"],b[3]))).data.dataset
    np.testing.assert_allclose(clamped[c.variable],np.maximum(ds[c.variable],0),rtol=0,atol=1e-10)
    netcdf(a,c.variable);netcdf(clamped,c.variable)
    log(case=31,retained_forest_cells=36,independent_real_projection=True,NC=True)
