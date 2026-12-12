"""Canonical accumulation, non-imputing quarantine and native monthly clipping."""
from contextlib import ExitStack
from io import BytesIO
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.desktop.field_workflows import selected_result, verify
from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from ecodata.desktop.workflow_inputs import bind_workflow_inputs
from test_batch026_station_grid_gap_nearest import V, daily, APP, OLD, REGISTRY
from test_batch027_station_semantic_day import native

A={"semantic":"temporal.semantic_resample","spike":"quality.robust_spike_mask","monthly":"raster_task.nonnegative"}
B={"semantic":"fusion.station_grid_ratio","spike":"fusion.station_grid_affine","monthly":"fusion.station_grid_monthly_ratio"}
GAPS=[8,31]
RATIO=1.65
ALPHA=1.65
OFFSET=2.8
FACTORS=np.linspace(.74,2.19,12)


def prepare(folder,mode,move=0.,prior=0.,bad=None):
    folder.mkdir()
    p=(13.+np.arange(len(APP))%11).astype(float)
    p[GAPS]=np.nan
    station=daily(APP,p[:,None,None],site=True,role="observations")
    if mode=="semantic":
        current=native(APP);earlier=native(OLD,role="historical_simulation")
        current[V].values[17,3,3]+=move
        modeled=current[V].values[:,3,3].reshape(-1,2).sum(1)
        previous=earlier[V].values[:,3,3].reshape(-1,2).sum(1)
        station[V].attrs["physical_definition"]="UTC daily accumulated precipitation depth"
        ref=daily(OLD,(previous*(RATIO+prior))[:,None,None],site=True,role="training_reference")
        ref[V].attrs["physical_definition"]=station[V].attrs["physical_definition"]
        expect=modeled*(RATIO+prior)
        params={"target_time_frequency":"1D"}
    else:
        model=5.+(np.arange(len(APP))%13.)[:,None,None]+np.zeros((1,7,7))
        past=4.+(np.arange(len(OLD))%17.)[:,None,None]+np.zeros((1,7,7))
        if mode=="spike":
            ref=daily(OLD,(ALPHA*past[:,3,3]+OFFSET+prior)[:,None,None],site=True,role="training_reference")
            model[1,3,3]=153.
            model[GAPS[0],3,3]+=move
            past[[40,80,120],3,3]=[196.,240.,213.]
            if bad=="used-spike":model[GAPS[0],3,3]=320.
            expect=ALPHA*model[:,3,3]+OFFSET+prior
            params={"k_sigma":8.5,"clip_mode":"median" if bad=="imputation" else "nan"}
        else:
            model[GAPS,3,3]=[-2.25+move,-4.]
            past[OLD.day==10,3,3]=-2.8
            reference=np.clip(past[:,3,3],0,None)*(FACTORS[OLD.month-1]+prior)
            ref=daily(OLD,reference[:,None,None],site=True,role="training_reference")
            expect=np.clip(model[:,3,3],0,None)*(FACTORS[APP.month-1]+prior)
            params={}
        current=daily(APP,model);earlier=daily(OLD,past,role="historical_simulation")
    if bad=="partial-month":earlier=earlier.isel(time=slice(1,None));ref=ref.isel(time=slice(1,None))
    if bad=="wrong-station":ref.attrs["station_id"]="different-real-site"
    if bad=="model-measured":current.attrs["source_role"]="measured"
    if bad=="holdout":ref.attrs["split"]="final_test"
    if bad=="wrong-clock":earlier.time_bounds.values[5,0]+=np.timedelta64(1,"h")
    paths=[current,station,earlier,ref]
    for j,ds in enumerate(paths):ds.to_netcdf(folder/f"{j:02d}.nc")
    sc,_=Scanner().scan(folder)
    ids=[next(f"D{i}.F{j}" for j,d in enumerate(r["fields"],1) if d["name"]==V) for i,r in enumerate(sc["rows"],1)]
    pack=make_field_workflow_protocol(sc,dict(fields=ids),{},{})
    graph=dict(nodes=[dict(id="a",algorithm=A[mode],parents=[ids[0]],parameters=params),
                      dict(id="b",algorithm=B[mode],parents=["a"],parameters={})],output="b")
    row=field_workflow_option(dict(graph=graph,variable=V),dict(id="b39-native-rain-through-original-station",field_workflow_protocol=pack))
    return sc,row,station,expect


def actual(folder,mode,**kwargs):
    sc,row,station,past=prepare(folder,mode,**kwargs)
    verify(sc,[row]);assert row["field_trial_passed"],row["field_trials"]
    result=selected_result(sc,row)
    review,=result["original_report"]
    assert review["output_read_back"] and not review.get("formal_acceptance")
    assert [x["algorithm"] for x in review["executed_graph"]["nodes"]]==[A[mode],B[mode]]
    note=next(r["outputs"]["field"]["metadata"]["report"] for r in review["trace"] if r["operation"]==B[mode])
    assert note["training_pairs"]==(363 if mode=="spike" else 366)
    fit=note["historical_replay"];assert fit["operations"]==[A[mode]] and not fit["application_labels_used_for_fitting"]
    if mode=="spike":
        assert note["excluded_nonfinite_training_pairs"]==3
        assert fit["checked_model_spike_quarantine"]["application"]["matched_station_days_with_screened_model"]==1
    if mode=="monthly":
        assert fit["complete_earlier_utc_projection_months"]
        np.testing.assert_allclose(note["coefficients"]["monthly_ratio"],FACTORS+kwargs.get("prior",0.),rtol=0,atol=1e-10)
    with xr.open_dataset(BytesIO(result["files"][0][1])) as opened:
        v=opened[V].values[:,0,0]
        original=station[V].values[:,0,0]
        keep=np.isfinite(original)
        np.testing.assert_array_equal(v[keep],original[keep])
        np.testing.assert_allclose(v[GAPS],past[GAPS],rtol=0,atol=1e-9)
        np.testing.assert_array_equal(opened.time_bounds,station.time_bounds)
        np.testing.assert_array_equal(np.flatnonzero(opened[V+"__recovered"]),GAPS)
        return v.copy()


@pytest.mark.parametrize("mode,shift,change",[("semantic",3.8,6.27),("spike",3.8,6.27),("monthly",6.25,4.*FACTORS[APP[8].month-1])])
def test_native_rain_actual_upstream_and_independent_station_positive(tmp_path,mode,shift,change):
    z=actual(tmp_path/"original",mode)
    altered=actual(tmp_path/"A-only",mode,move=shift)
    np.testing.assert_array_equal(np.flatnonzero(abs(altered-z)>1e-8),[8])
    assert altered[8]-z[8]==pytest.approx(change)
    b=actual(tmp_path/"independent-older-original",mode,move=shift,prior=.21)
    assert abs(b[8]-altered[8])>.1
    if mode=="spike":np.testing.assert_allclose((b-altered)[GAPS],.21,rtol=0,atol=1e-8)


@pytest.mark.parametrize("mode,bad,text",[
    ("semantic","holdout","Missing checked earlier"),("semantic","wrong-station","different physical station"),
    ("semantic","wrong-clock","contiguous"),("spike","imputation","not replacement"),
    ("spike","used-spike","cannot fill a missing measured station day"),("spike","model-measured","model provenance"),
    ("monthly","partial-month","complete earlier UTC calendar months"),("monthly","wrong-clock","accumulation intervals"),
])
def test_unsafe_old_clock_role_month_or_imputation_refuses(tmp_path,mode,bad,text):
    s,r,_,_=prepare(tmp_path/"negative",mode,bad=bad)
    with ExitStack() as stack,pytest.raises(ValueError,match=text):
        c,g,_=bind_workflow_inputs(s,r["field_bindings"],r["graph"],stack,full=True,resources=r.get("resource_bindings"),
                                 variable=V,registry=REGISTRY,task_id=r["task"])
        UnifiedAlgorithmPipeline(REGISTRY).run_graph(c,g,auto_bridge=False,allow_method_replanning=False)
