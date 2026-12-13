"""EQM uses an actual prior range-limited model, and declines two existing bias corrections."""
from dataclasses import replace
from io import BytesIO
import json

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms import native_range_eqm as e
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph,netcdf,run
from test_remediation50_cycle005_series import dry_prior,VAR
from test_remediation009_train_desktop import scan_graph
from test_remediation010_train_desktop import check_result

A=e.A
B=e.B
RATIO="bias.prior_series_ratio"
AFFINE="bias.prior_series_affine"
BOUNDS={"target_valid_range":[0.,60.]}
EQM={"nquantiles":10,"adjustment_kind":"+"}


def built(c,d,h,r):
    return replace(c,sources=(EcoDataBundle(d),),
                   parameters={**c.parameters,"prior_resources":{"historical_simulation":h,"training_reference":r}})


def bound_raw(c,d,h,r):
    prior={"training_reference":r[VAR].assign_attrs(split="train"),"historical_simulation":h[VAR].assign_attrs(split="train"),
           "calibration_source_id":d.attrs["source_id"]}
    return replace(c,sources=(EcoDataBundle(d),),parameters=prior)


def range_inputs(alt):
    c,d,h,r,held=dry_prior(alt,A)
    t=np.arange(len(h.time))
    wet=(t%8==3)
    wet[[12,102,221]]=False
    h[VAR].values[wet,0,0]=46.+7*np.sin(t[wet]*.37)
    r[VAR].values[wet,0,0]=36.+4.8*np.sin(t[wet]*.32)
    r[VAR].values[~wet,0,0]=h[VAR].values[~wet,0,0]+.61+.11*np.sin(t[~wet]*.3)
    r[VAR].values[[12,102,221],0,0]=[.44,.62,45.8]
    return c,d,h,r,held


def chain(c,d,h,r,**params):
    return run(built(c,d,h,r),graph(("A",A,["source:0"],BOUNDS),("B",B,["A"],{**EQM,**params})))


@pytest.mark.parametrize("alt",[False,True])
def test_real_earlier_projection_changes_eqm_and_does_not_rewrite_actual_measured(alt):
    c,d,h,r,_=range_inputs(alt)
    before=r.copy(deep=True)
    a=chain(c,d,h,r)
    out=a.data.dataset
    receipt=a.report["resource_preparation"]["prior_graph_replay"]["native_range_eqm"]
    assert receipt["actual_application_count"]==receipt["actual_prior_model_count"]==3
    assert receipt["original_independent_measured_history_unmodified"] and receipt["output_is_not_clipped_after_eqm"]
    xr.testing.assert_identical(before,r)
    assert receipt["used_acceptance_labels_for_fitting"] is False
    # Untouched raw EQM with no clip is scientifically a different recipe.
    y=run(bound_raw(c,d,h,r),graph(("B",B,["source:0"],EQM))).data.dataset
    assert float(abs(out[VAR]-y[VAR]).max())>.25
    clip_only=run(c,graph(("A",A,["source:0"],BOUNDS))).data.dataset
    assert float(abs(out[VAR]-clip_only[VAR]).max())>.3
    # Saving/loading a pipeline product is not authority to discard its
    # checked preprocessing provenance or to feed stale unprocessed history.
    with xr.open_dataset(BytesIO(artifact(clip_only,"only-a.nc",VAR)[0][1])) as saved:
        detached=saved.load()
    with pytest.raises(ValueError,match="actual earlier same-range"):
        run(bound_raw(c,detached,h,r),graph(("B",B,["source:0"],EQM)))

    d2=d.copy(deep=True);d2[VAR].values[4,0,0]=.8
    change=chain(c,d2,h,r).data.dataset
    delta=(change[VAR]-out[VAR]).values.ravel()
    assert abs(delta[4])>.35 and np.max(abs(np.delete(delta,4)))<1e-9
    r2=r.copy(deep=True);r2[VAR].values[:]+=.41
    changed=chain(c,d,h,r2).data.dataset
    np.testing.assert_allclose(changed[VAR]-out[VAR],.41,rtol=0,atol=1e-9)
    h2=h.copy(deep=True)
    wet=(np.arange(h.time.size)%8)==3
    wet[[12,102,221]]=False
    h2[VAR].values[wet,0,0]+=2.5
    earlier=chain(c,d,h2,r).data.dataset
    assert abs(float(earlier[VAR].values[39,0,0]-out[VAR].values[39,0,0]))>.2

    np.testing.assert_array_equal(out.time_bounds,d.time_bounds)
    netcdf(out,VAR)
    print(json.dumps(dict(case="11-054",variant=int(alt),A_only_mm_day=float(abs(delta[4])),
               earlier_B_mm_day=float(abs(changed[VAR]-out[VAR]).max()),readback=True,
               prior_days=len(h.time),current_days=len(d.time),active_native_projection_count=3)))


@pytest.mark.parametrize("bad,reason",[("holdout","split=train"),("range","explicitly declared|bounds"),
                                        ("wrong_site","station|entity"),("wrong_time","identical actual UTC|historical clock"),
                                        ("gauge_violation","gauge exceeds"),("no_replay","cannot skip"),("output_violation","outside the declared physical")])
def test_scoped_eqm_requires_real_plan_not_after_trial_label_swaps(bad,reason):
    c,d,h,r,_=range_inputs(False)
    switch={}
    if bad=="holdout":r.attrs["split"]="holdout"
    if bad=="range":h[VAR].attrs["confirmed_station_output_bounds"]=[0.,64.]
    if bad=="wrong_site":r.attrs["station_id"]="unrelated-hillside-station"
    if bad=="wrong_time":
        r=r.assign_coords(time=r.time+np.timedelta64(1,"D"));r.time_bounds.values[:]+=np.timedelta64(1,"D")
        r.time.attrs.update(timezone="UTC",bounds="time_bounds")
    if bad=="gauge_violation":r[VAR].values[31,0,0]=64.
    if bad=="no_replay":switch["replay_training_prefix"]=False
    if bad=="output_violation":c,d,h,r,_=dry_prior(False,A)
    with pytest.raises(ValueError,match=reason):
        chain(c,d,h,r,**switch)


@pytest.mark.parametrize("alt",[False,True])
@pytest.mark.parametrize("method,ident",[(RATIO,"11-004"),(AFFINE,"11-009")])
def test_real_same_rain_independent_alternatives_but_never_double_train(alt,method,ident):
    c,d,h,r,held=dry_prior(alt,"none")
    bypass=bound_raw(c,d,h,r)
    a=("A",method,["source:0"],{})
    b=("B",B,["source:0"],EQM)
    if method==AFFINE:
        x,y=np.polyfit(h[VAR].values[:,0,0],r[VAR].values[:,0,0],1)
        state=xr.Dataset(dict(affine_slope=xr.DataArray(x),affine_intercept=xr.DataArray(y)))
    else:
        state=xr.Dataset(dict(mean_ratio=xr.DataArray(float(r[VAR].sum()/h[VAR].sum()))))
    state.attrs.update(calibration_source_id=d.attrs["source_id"],training_end=str(h.time.values[-1]),unit=h[VAR].attrs["units"])
    withA=replace(bypass,parameters={**bypass.parameters,"fitted_state":state})
    aa=run(withA,graph(a)).data.dataset
    bb=run(bypass,graph(b)).data.dataset
    da,db=[float(abs(z[VAR]-d[VAR]).max()) for z in (aa,bb)]
    assert da>.3 and db>.3
    netcdf(aa,VAR);netcdf(bb,VAR)
    with pytest.raises(ValueError,match="second bias correction") as exc:
        run(withA,graph(a,("B",B,["A"],EQM)))
    with xr.open_dataset(BytesIO(artifact(aa,"a.nc",VAR)[0][1])) as reopened:
        x=reopened.load()
    with pytest.raises(ValueError,match="second bias correction"):
        run(replace(bypass,sources=(EcoDataBundle(x),)),graph(b))
    # No scoring: the held file is excluded altogether; cannot be a train source.
    assert set(h.time.values).isdisjoint(held.time.values)
    print(json.dumps(dict(case=ident,variant=int(alt),A_independent_mm_day=da,B_independent_mm_day=db,
                          earlier=len(h.time),application=len(d.time),detached_still_refused=True,
                          serial_error=str(exc.value),readback=True)))


def test_native_same_range_eqm_in_ordinary_desktop(tmp_path):
    c,d,h,r,_=range_inputs(True)
    for ds in (h,r):ds.attrs["ecodata_resource_variable"]=VAR
    files={"current.nc":(d,VAR),"earlier-actual.nc":(r,VAR),"earlier-model.nc":(h,VAR)}
    n=graph(("A",A,["source:0"],BOUNDS),("B",B,["A"],EQM))["nodes"]
    scan,row=scan_graph(tmp_path,files,n,unit="mm/day")
    assert set(row["resource_bindings"])=={"historical_simulation","training_reference"}
    check_result(scan,row,VAR,chain(c,d,h,r).data.dataset,"11-054",minimum=5)
