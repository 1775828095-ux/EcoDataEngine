"""Exact Batch 11 calibration routes: genuine physical units, real daily history, guard."""
from io import BytesIO
from dataclasses import replace
import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop import field_workflows
from test_batch010_station_ratio_and_daily_scaling import configure_desktop, station_fixture, daily_scaling_context
from test_workflow_station_series import dataset, graph
from test_batch009_station_affine_history import VAR,SIM,REG,EARLY,LATER

AFFINE="bias.prior_series_affine"
DQM="bias.xsdba_dqm"
LINEAR="reconstruction.daily_linear"
UNITS="units.harmonize"

def fit_graph(a,b,replay=True,a_options=None,b_options=None):
    g=graph(a,b,options=a_options)
    g["nodes"][-1]["parameters"]={**(b_options or {}),**({"replay_training_prefix":True} if replay else {})}
    return g

def choose_scale(app,hist,gauge):
    return np.polyval(np.polyfit(hist[VAR].values[:,0,0]*1000,gauge[VAR].values[:,0,0],1),app[VAR].values[:,0,0]*1000)

def test_24_stable_unit_bridge_calibrates_from_same_replayed_converted_history(tmp_path):
    app,hist,gauge,held=station_fixture()
    for ds in (app,hist):
        vals=ds[VAR].values
        for i in np.flatnonzero(np.isnan(vals[:,0,0])):
            vals[i,0,0]=.5*(vals[i-1,0,0]+vals[i+1,0,0])
        vals[:]/=1000.
        ds[VAR].attrs["units"]="m/day"
    g=fit_graph(UNITS,AFFINE,a_options={"target_unit":"mm/day"})
    pipe=UnifiedAlgorithmPipeline(REG)
    result=pipe.run_graph(daily_scaling_context(app,hist,gauge),g,auto_bridge=False)
    ds=result.data.dataset
    expected=choose_scale(app,hist,gauge)
    np.testing.assert_allclose(ds[VAR].values[:,0,0],expected,rtol=0,atol=1e-10)
    assert ds[VAR].attrs["units"]=="mm/day"
    proof=result.report["resource_preparation"]["prior_graph_replay"]
    assert proof["operations"]==[UNITS] and proof["training_records"]==70
    trace=[row for row in result.report["trace"] if row["operation"]==UNITS][0]
    assert trace["outputs"]["field"]["metadata"]["report"]["to_unit"]=="mm/day"
    assert ds.attrs["calibration_signature"]=="prior_series_affine"
    changed=app.copy(deep=True);changed[VAR].values[7,0,0]+=.001
    out=pipe.run_graph(daily_scaling_context(changed,hist,gauge),g,auto_bridge=False).data.dataset
    slope=np.polyfit(hist[VAR].values[:,0,0]*1000,gauge[VAR].values[:,0,0],1)[0]
    assert np.flatnonzero(abs(out[VAR].values[:,0,0]-ds[VAR].values[:,0,0])>1e-10).tolist()==[7]
    assert float(out[VAR].values[7,0,0]-ds[VAR].values[7,0,0])==pytest.approx(slope)
    wrong=hist.copy(deep=True);wrong[VAR].attrs["units"]="mm/day"
    with pytest.raises(ValueError,match="explicitly matching units"):
        pipe.run_graph(daily_scaling_context(app,wrong,gauge),g,auto_bridge=False)
    scan,row=configure_desktop(tmp_path,dict(app=app,hist=hist,gauge=gauge,held=held),
                               fit_graph(UNITS,AFFINE,replay=False,a_options={"target_unit":"mm/day"}),reference=True)
    field_workflows.verify(scan,[row]);assert row["field_trial_passed"],row["field_trials"]
    lock=scan["_workflow_sample_locks"][(row["task"],VAR)]
    assert len(lock.days)==9 and set(lock.days).isdisjoint(*scan["_workflow_development_days"].values())
    final=field_workflows.selected_result(scan,row)
    report=final["original_report"][0]
    assert report["formal_acceptance"]["score"]["status"]=="scored"
    assert report["formal_acceptance"]["score"]["pairs"]==9
    with xr.open_dataset(BytesIO(final["files"][0][1])) as out:
        np.testing.assert_allclose(out[VAR].values[:,0,0],expected,rtol=0,atol=1e-10)
        np.testing.assert_array_equal(out.time_bounds.values,app.time_bounds.values)

def dqm_fixture():
    app=dataset("D",42,daily=True,station=True,earliest=LATER)
    hist=dataset("D",730,daily=True,station=True,earliest="2022-01-01",split="train")
    gauge=dataset("D",730,daily=True,station=True,measured=True,earliest="2022-01-01",split="train")
    held=dataset("D",42,daily=True,station=True,measured=True,earliest=LATER,split="holdout")
    for ds,gaps in ((app,(3,35)),(hist,(8,100,200,500)),(gauge,()),(held,())):
        t=np.arange(ds.sizes["time"],dtype=float)
        values=12.+3*np.sin(t*.13)+.8*np.cos(t*.037)+.013*t
        if ds is gauge or ds is held: values=13.6+3.7*np.sin(t*.131+.10)+.9*np.cos(t*.031)+.015*t
        ds[VAR].values[:,0,0] = values
        ds[VAR].values[list(gaps),0,0]=np.nan
        ds[VAR].attrs["physical_definition"]="same UTC 24-hour accumulated precipitation"
        ds.time.encoding["units"]=ds.time_bounds.encoding["units"]="days since 2000-01-01"
    for ds,role in ((hist,"historical_simulation"),(gauge,"training_reference")):
        ds.attrs.update(ecodata_resource_role=role,ecodata_resource_for=SIM,ecodata_resource_variable=VAR)
    for ds in (app,hist):ds.attrs["source_role"]="forecast"
    gauge.attrs["ecodata_resource_provenance"]="measured"
    held.attrs.update(source_id="independent-unseen-rain-gauge",source_role="independent_validation")
    return app,hist,gauge,held

def linear_dqm_graph(replay=True,gap=None):
    return fit_graph(LINEAR,DQM,replay=replay,a_options={"max_gap_days":gap} if gap else {},
                     b_options=dict(nquantiles=10,adjustment_kind="+"))

def repaired(ds):
    a=ds[VAR].copy(deep=True);vals=a.values[:,0,0]
    mask=np.isnan(vals)
    vals[mask]=np.interp(np.flatnonzero(mask),np.flatnonzero(~mask),vals[~mask])
    return a

def _actual_dqm(app,hist,gauge):
    return UnifiedAlgorithmPipeline(REG).run_graph(daily_scaling_context(app,hist,gauge),
                       linear_dqm_graph(),auto_bridge=False,allow_method_replanning=False)

def test_49_daily_linear_dqm_actual_two_year_history_and_desktop_lock(tmp_path):
    app,hist,gauge,held=dqm_fixture()
    result=_actual_dqm(app,hist,gauge)
    normal=result.data.dataset
    assert np.isfinite(normal[VAR]).all() and float(normal[VAR].min())>0
    assert normal[VAR+"__recovered"].values[:,0,0].nonzero()[0].tolist()==[3,35]
    assert float(abs(normal[VAR]-repaired(app)).max())>.2
    proof=result.report["resource_preparation"]["prior_graph_replay"]
    assert proof["operations"]==[LINEAR] and proof["training_records"]==730
    assert proof["daily_linear_dqm"]["historical_recovered_count"]==4
    assert proof["daily_linear_dqm"]["application_recovered_count"]==2
    assert proof["daily_linear_dqm"]["independent_measurements_unmodified"]
    assert proof["used_application_values_for_fitting"] is False
    alt=app.copy(deep=True);alt[VAR].values[2,0,0]+=.9
    modified=_actual_dqm(alt,hist,gauge).data.dataset
    assert abs(float(modified[VAR].values[3,0,0]-normal[VAR].values[3,0,0]))>.1
    # Separate direct xsdba call on independently recovered old/new arrays:
    # numpy fills are equivalent to the registered daily linear algorithm.
    expected=UnifiedAlgorithmPipeline(REG).run_graph(
        replace(daily_scaling_context(app,hist,gauge),
          sources=(EcoDataBundle(app.assign({VAR:repaired(app)})),),
          parameters=dict(training_reference=gauge[VAR].assign_attrs(split="train"),
                          historical_simulation=repaired(hist).assign_attrs(split="train"))),
        dict(nodes=[dict(id="independent",algorithm=DQM,parents=["source:0"],parameters=dict(nquantiles=10,adjustment_kind="+"))],
             output="independent"),auto_bridge=False).data.dataset
    np.testing.assert_allclose(normal[VAR].values,expected[VAR].values,rtol=0,atol=1e-10)
    scan,row=configure_desktop(tmp_path,dict(app=app,hist=hist,gauge=gauge,held=held),linear_dqm_graph(replay=False),
                               reference=True)
    field_workflows.verify(scan,[row]);assert row["field_trial_passed"],row["field_trials"]
    lock=scan["_workflow_sample_locks"][(row["task"],VAR)]
    assert len(lock.days)==9 and set(lock.days).isdisjoint(*scan["_workflow_development_days"].values())
    final=field_workflows.selected_result(scan,row)
    report=final["original_report"][0]
    assert report["formal_acceptance"]["score"]["status"]=="scored"
    assert report["formal_acceptance"]["score"]["pairs"]==9
    with xr.open_dataset(BytesIO(final["files"][0][1])) as out:
        np.testing.assert_allclose(out[VAR],normal[VAR],rtol=0,atol=1e-10)
        np.testing.assert_array_equal(out.time_bounds.values,app.time_bounds.values)

@pytest.mark.parametrize("bad,reason",[
    ("short","complete earlier year"),("untouched_gauge","Recovered values"),("wrong_station","spatial support coordinates"),
    ("negative","negative"),("long_gap","short interior gaps"),("no_history_replay","same-prefix"),("too_many_gaps","reconstructed fraction"),
])
def test_49_fails_closed_on_unproven_precipitation_support(bad,reason):
    app,hist,gauge,_=dqm_fixture()
    if bad=="short":hist,gauge=(ds.isel(time=slice(0,70)) for ds in (hist,gauge))
    if bad=="untouched_gauge":
        gauge[VAR+"__recovered"]=xr.zeros_like(gauge[VAR],dtype="uint8");gauge[VAR+"__recovered"].values[8,0,0]=1
    if bad=="wrong_station":gauge=gauge.assign_coords(lon=gauge.lon+.02)
    if bad=="negative":gauge[VAR].values[10,0,0]=-1
    if bad=="long_gap":hist[VAR].values[40:44,0,0]=np.nan
    if bad=="too_many_gaps":hist[VAR].values[25:490:8,0,0]=np.nan
    if bad=="no_history_replay":
        ctx=replace(daily_scaling_context(app,hist,gauge),parameters=dict(
            training_reference=gauge[VAR].assign_attrs(split="train"),historical_simulation=repaired(hist).assign_attrs(split="train")))
        with pytest.raises(ValueError,match=reason):
            UnifiedAlgorithmPipeline(REG).run_graph(ctx,linear_dqm_graph(replay=False),auto_bridge=False)
        return
    with pytest.raises(ValueError,match=reason):
        _actual_dqm(app,hist,gauge)


@pytest.mark.parametrize("ordinal,first",[(4,"bias.prior_series_ratio"),(9,"bias.prior_series_affine")])
def test_4_9_actual_first_precipitation_fit_blocks_second_eqm(ordinal,first):
    eqm="bias.xsdba_eqm"
    app,hist,gauge,_=dqm_fixture()
    completed_app=app.assign({VAR:repaired(app)})
    completed_hist=repaired(hist)
    x=completed_hist.values[:,0,0];y=gauge[VAR].values[:,0,0]
    slope,intercept=np.polyfit(x,y,1)
    fit=(dict(mean_ratio=xr.DataArray(y.sum()/x.sum())) if ordinal==4 else
         dict(affine_slope=xr.DataArray(slope),affine_intercept=xr.DataArray(intercept)))
    state=xr.Dataset(fit,attrs=dict(calibration_source_id=SIM,training_end=str(hist.time.values[-1])))
    ctx=replace(daily_scaling_context(app,hist,gauge),sources=(EcoDataBundle(completed_app),),
                parameters=dict(fitted_state=state,training_reference=gauge[VAR].assign_attrs(split="train"),
                                historical_simulation=completed_hist.assign_attrs(split="train")))
    pipe=UnifiedAlgorithmPipeline(REG)
    a=dict(id="first",algorithm=first,parents=["source:0"],parameters={})
    a_output=pipe.run_graph(ctx,dict(nodes=[a],output="first"),auto_bridge=False).data.dataset
    assert a_output.attrs["calibration_signature"]==first.removeprefix("bias.")
    assert float(abs(a_output[VAR]-completed_app[VAR]).max())>.1
    b=dict(id="second",algorithm=eqm,parents=["source:0"],parameters=dict(nquantiles=10,adjustment_kind="+"))
    standalone=pipe.run_graph(ctx,dict(nodes=[b],output="second"),auto_bridge=False).data.dataset
    assert np.isfinite(standalone[VAR]).all() and standalone.attrs["bias_adjustment_applied"]==eqm
    with pytest.raises(ValueError,match="second bias correction"):
        pipe.run_graph(ctx,dict(nodes=[a,{**b,"parents":["first"]}],output="second"),auto_bridge=False)


def test_49_refuses_negative_output_from_real_dqm_without_relabeling_or_clamping():
    app,hist,gauge,_=dqm_fixture()
    app[VAR].values[:]*=.055
    gauge[VAR].values[:]*=.2
    with pytest.raises(ValueError,match="nonnegative precipitation output"):
        _actual_dqm(app,hist,gauge)
