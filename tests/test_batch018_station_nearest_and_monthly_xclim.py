"""Exact Batch 18 nearest and linear station replay, plus physical monthly rates."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop import field_workflows
from ecodata.desktop.pair_processing import artifact
from test_batch009_station_affine_history import VAR,REG,SIM,GEO,fixture,runtime,assembled,expected_parent
from test_batch010_station_ratio_and_daily_scaling import configure_desktop,daily_scaling_context,station_fixture
from test_batch011_unit_affine_daily_dqm import dqm_fixture,repaired,fit_graph
from test_workflow_station_series import dataset

AFFINE="bias.prior_series_affine"
MODERN="spatial.regrid.nearest"
DAILY_NEAREST="reconstruction.daily_nearest"
LINEAR="reconstruction.daily_linear"
DQM="bias.xsdba_dqm"
SCALING="bias.xsdba_scaling"
MONTHLY="bias.prior_series_monthly_ratio"
XCLIM="temporal.xclim_statistics"

def test_003_modern_nearest_real_registered_station_refit_and_desktop_lock(tmp_path):
    app,hist,gauge,_=fixture()
    p=UnifiedAlgorithmPipeline(REG)
    g=assembled(MODERN)
    r=p.run_graph(runtime(app,gauge,hist),g,auto_bridge=False)
    assert [node["algorithm"] for node in r.report["graph"]["nodes"]]==[MODERN,"bridge.station_series",AFFINE]
    dst=r.data.dataset
    slope,offset=np.polyfit(expected_parent(hist,MODERN),gauge[VAR].values[:,0,0],1)
    want=slope*expected_parent(app,MODERN)+offset
    np.testing.assert_allclose(dst[VAR].values[:,0,0],want,rtol=0,atol=1e-10)
    assert dst[VAR].attrs["spatial_semantics"]=="point_estimate" and dst[VAR].attrs["source_role"]=="model_estimate"
    alt=app.copy(deep=True);alt[VAR].values[7,3,3]+=2.5
    changed=p.run_graph(runtime(alt,gauge,hist),g,auto_bridge=False).data.dataset
    d=(changed[VAR]-dst[VAR]).values[:,0,0]
    assert np.flatnonzero(abs(d)>1e-10).tolist()==[7] and d[7]==pytest.approx(2.5*slope)
    rr=r.report["resource_preparation"]["prior_graph_replay"]
    assert rr["operations"]==[MODERN,"bridge.station_series"] and rr["training_records"]==70
    new_gauge=gauge.copy(deep=True);new_gauge[VAR].values+=.4
    shifted=p.run_graph(runtime(app,new_gauge,hist),g,auto_bridge=False).data.dataset
    np.testing.assert_allclose((shifted[VAR]-dst[VAR]).values,.4,rtol=0,atol=1e-10)
    scan,row=configure_desktop(tmp_path,dict(app=app,hist=hist,gauge=gauge),
           assembled(MODERN,replay=False,with_bridge=False),geometry=True)
    field_workflows.verify(scan,[row]);assert row["field_trial_passed"],row["field_trials"]
    lock=scan["_workflow_sample_locks"][(row["task"],VAR)]
    assert len(lock.days)==9 and all(set(lock.days).isdisjoint(d) for d in scan["_workflow_development_days"].values())
    final=field_workflows.selected_result(scan,row)
    assert final["original_report"][0]["formal_acceptance"]["score"]["status"]=="not_scored"
    with xr.open_dataset(BytesIO(final["files"][0][1])) as out:
        np.testing.assert_allclose(out[VAR].values[:,0,0],want,rtol=0,atol=1e-10)
        np.testing.assert_array_equal(out.time_bounds.values,app.time_bounds.values)

def two_days_fixture():
    app,hist,gauge,held=dqm_fixture()
    app[VAR].values[8:10,0,0]=np.nan
    hist[VAR].values[9,0,0]=np.nan
    return app,hist,gauge,held

def nearest_oracle(ds):
    result=ds[VAR].copy(deep=True)
    data=result.values[:,0,0]
    known=np.flatnonzero(np.isfinite(data))
    for missing in np.flatnonzero(~np.isfinite(data)):
        data[missing]=data[known[np.argmin(abs(known-missing))]]
    return result

def regrid_graph(a,b,replay=True):
    return fit_graph(a,b,replay=replay,b_options=dict(adjustment_kind="+",**({"nquantiles":10} if b==DQM else {})))

def matched_dqm(app,hist,gauge,consumer=DQM,kind="+"):
    g=regrid_graph(DAILY_NEAREST,consumer)
    g["nodes"][-1]["parameters"]["adjustment_kind"]=kind
    return UnifiedAlgorithmPipeline(REG).run_graph(daily_scaling_context(app,hist,gauge),g,auto_bridge=False)

def independent_nearest_dqm(app,hist,gauge):
    ctx=replace(daily_scaling_context(app,hist,gauge),
                sources=(EcoDataBundle(app.assign({VAR:nearest_oracle(app)})),),
                parameters=dict(historical_simulation=nearest_oracle(hist).assign_attrs(split="train"),
                                training_reference=gauge[VAR].assign_attrs(split="train")))
    g=dict(nodes=[dict(id="x",algorithm=DQM,parents=["source:0"],parameters=dict(nquantiles=10,adjustment_kind="+"))],
           output="x")
    return UnifiedAlgorithmPipeline(REG).run_graph(ctx,g,auto_bridge=False).data.dataset

def test_039_nearest_uses_real_right_neighbor_for_two_day_gap_then_dqm(tmp_path):
    app,hist,gauge,held=two_days_fixture()
    result=matched_dqm(app,hist,gauge)
    ds=result.data.dataset
    expected=independent_nearest_dqm(app,hist,gauge)
    np.testing.assert_allclose(ds[VAR],expected[VAR],rtol=0,atol=1e-10)
    proof=result.report["resource_preparation"]["prior_graph_replay"]
    assert proof["operations"]==[DAILY_NEAREST] and proof["training_records"]==730
    assert proof["daily_nearest_dqm"]["application_recovered_count"]==4
    assert proof["daily_nearest_dqm"]["historical_recovered_count"]==5
    assert proof["daily_nearest_dqm"]["nearest_original_model_day_verified"]
    assert not proof["used_application_values_for_fitting"]
    assert ds[VAR+"__recovered"].values[:,0,0].nonzero()[0].tolist()==[3,8,9,35]
    near=nearest_oracle(app).values[:,0,0]
    assert near[8]==app[VAR].values[7,0,0] and near[9]==app[VAR].values[10,0,0]
    assert not np.isclose(near[9],near[8])
    raw=app.copy(deep=True);raw[VAR].values[10,0,0]+=.95
    changed=matched_dqm(raw,hist,gauge).data.dataset
    np.testing.assert_allclose(changed[VAR],independent_nearest_dqm(raw,hist,gauge)[VAR],rtol=0,atol=1e-10)
    assert abs(float(changed[VAR].values[9,0,0]-ds[VAR].values[9,0,0]))>.5
    scan,row=configure_desktop(tmp_path,dict(app=app,hist=hist,gauge=gauge,held=held),
                              regrid_graph(DAILY_NEAREST,DQM,replay=False),reference=True)
    field_workflows.verify(scan,[row]);assert row["field_trial_passed"],row["field_trials"]
    lock=scan["_workflow_sample_locks"][(row["task"],VAR)]
    assert len(lock.days)==9
    final=field_workflows.selected_result(scan,row)
    assert final["original_report"][0]["formal_acceptance"]["score"]["pairs"]==9
    with xr.open_dataset(BytesIO(final["files"][0][1])) as reopen:
        np.testing.assert_allclose(reopen[VAR],ds[VAR],rtol=0,atol=1e-10)
        np.testing.assert_array_equal(reopen.time_bounds.values,app.time_bounds.values)

@pytest.mark.parametrize("issue,reason",[("too_long","short interior"),("leading","short interior"),
    ("other_method","approved"),("multiplicative","additive"),("site","support coordinates"),
    ("overlap","before the original")])
def test_039_nearest_dqm_rejects_unreviewed_or_overlapping_history(issue,reason):
    app,hist,gauge,_=two_days_fixture()
    b=DQM;kind="+"
    if issue=="too_long":hist[VAR].values[8:11,0,0]=np.nan
    if issue=="leading":hist[VAR].values[0,0,0]=np.nan
    if issue=="other_method": b="bias.xsdba_eqm"
    if issue=="multiplicative":kind="*"
    if issue=="site":gauge=gauge.assign_coords(lon=gauge.lon+.017)
    if issue=="overlap":gauge=gauge.assign_coords(time=app.time.values[0]+np.arange(gauge.sizes["time"])*np.timedelta64(1,"D"))
    with pytest.raises(ValueError,match=reason):
        matched_dqm(app,hist,gauge,b,kind)

def test_043_original_linear_gap_recovery_then_same_station_history_scaling(tmp_path):
    app,hist,gauge,held=dqm_fixture()
    p=UnifiedAlgorithmPipeline(REG)
    graph=regrid_graph(LINEAR,SCALING)
    result=p.run_graph(daily_scaling_context(app,hist,gauge),graph,auto_bridge=False)
    ds=result.data.dataset
    shift=float((gauge[VAR]-repaired(hist)).mean())
    np.testing.assert_allclose(ds[VAR].values,repaired(app).values+shift,rtol=0,atol=1e-10)
    proof=result.report["resource_preparation"]["prior_graph_replay"]
    assert proof["operations"]==[LINEAR] and proof["training_records"]==730
    raw=app.copy(deep=True);raw[VAR].values[2,0,0]+=.8
    altered=p.run_graph(daily_scaling_context(raw,hist,gauge),graph,auto_bridge=False).data.dataset
    delta=(altered[VAR]-ds[VAR]).values[:,0,0]
    assert np.flatnonzero(abs(delta)>1e-10).tolist()==[2,3]
    np.testing.assert_allclose(delta[[2,3]],[.8,.4],rtol=0,atol=1e-10)
    scan,row=configure_desktop(tmp_path,dict(app=app,hist=hist,gauge=gauge,held=held),regrid_graph(LINEAR,SCALING,replay=False),reference=True)
    field_workflows.verify(scan,[row]);assert row["field_trial_passed"],row["field_trials"]
    final=field_workflows.selected_result(scan,row)
    assert final["original_report"][0]["formal_acceptance"]["score"]["pairs"]==9
    with xr.open_dataset(BytesIO(final["files"][0][1])) as out:
        np.testing.assert_allclose(out[VAR],ds[VAR],rtol=0,atol=1e-10)
        np.testing.assert_array_equal(out.time_bounds.values,app.time_bounds.values)

def independent_monthly_state(unit):
    _,hist,gauge,_=dqm_fixture()
    h=repaired(hist)
    model=h.groupby("time.month").sum()
    independent=gauge[VAR].groupby("time.month").sum()
    ratios=(independent/model).squeeze(("lat","lon"),drop=True)
    return xr.Dataset({"monthly_ratio":ratios},attrs=dict(unit=unit,calibration_source_id=SIM,
                           training_end=str(hist.time.values[-1])))

def rate_monthly_inputs(unit="mm/day"):
    raw=dataset("D",60,daily=True,station=True,earliest="2024-01-01",unit=unit)
    raw[VAR].attrs["temporal_semantics"]="interval_mean" if unit=="mm/day" else "interval_total"
    state=independent_monthly_state(unit)
    a=dict(id="monthly_correction",algorithm=MONTHLY,parents=["source:0"],parameters={})
    return raw,state,a

def xclim_monthly(a,kind,meaning):
    return dict(nodes=[a,dict(id="statistics",algorithm=XCLIM,parents=["monthly_correction"],
                  parameters=dict(statistic=kind,temporal_semantics=meaning,target_frequency="MS",ape_complete_periods=True))],
                output="statistics")

@pytest.mark.parametrize("unit,kind,meaning",[("mm/day","mean","interval_mean"),("mm","sum","interval_total")])
def test_049_xclim_uses_actual_calendar_months_and_valid_rate_or_amount(unit,kind,meaning):
    raw,fit,first=rate_monthly_inputs(unit)
    p=UnifiedAlgorithmPipeline(REG)
    c=replace(daily_scaling_context(raw,raw,raw),parameters=dict(fitted_state=fit))
    g=xclim_monthly(first,kind,meaning)
    r=p.run_graph(c,g,auto_bridge=False)
    out=r.data.dataset
    calibrated=raw[VAR]*fit.monthly_ratio.sel(month=raw.time.dt.month)
    expected=getattr(calibrated.resample(time="MS"),kind)().values
    np.testing.assert_allclose(out[VAR].values,expected,rtol=0,atol=1e-10)
    assert out[VAR].attrs["units"]==unit and out[VAR].attrs["temporal_semantics"]==meaning
    assert out.contributing_sample_count.values[:,0,0].tolist()==[31,29]
    spec=np.array([["2024-01-01","2024-02-01"],["2024-02-01","2024-03-01"]],dtype="datetime64[ns]")
    np.testing.assert_array_equal(out.time_bounds.values,spec)
    raw2=raw.copy(deep=True);raw2[VAR].values[5,0,0]+=.8
    later=p.run_graph(replace(c,sources=(EcoDataBundle(raw2),)),g,auto_bridge=False).data.dataset
    delta=(later[VAR]-out[VAR]).values[:,0,0]
    assert delta[0]==pytest.approx(.8*float(fit.monthly_ratio.sel(month=1))/(31 if kind=="mean" else 1))
    assert delta[1]==pytest.approx(0)
    file,_=artifact(out,"real-monthly-period-rate-or-amount.nc",VAR)
    with xr.open_dataset(BytesIO(file[1])) as verify:
        np.testing.assert_allclose(verify[VAR].values,expected)
        np.testing.assert_array_equal(verify.time_bounds.values,spec)

@pytest.mark.parametrize("kind",["sum","accumulation"])
def test_049_actual_live_monthly_ratio_rate_cannot_be_renamed_interval_total(kind):
    raw,fit,first=rate_monthly_inputs()
    p=UnifiedAlgorithmPipeline(REG)
    c=replace(daily_scaling_context(raw,raw,raw),parameters=dict(fitted_state=fit))
    g=xclim_monthly(first,kind,"interval_total")
    with pytest.raises(ValueError,match="actual daily rates|actual verified daily rate"):
        p.run_graph(c,g,auto_bridge=False)


@pytest.mark.parametrize("ordinal,a,b,kind",[
  (47,"spatial.xarray_median",AFFINE,"median"),
  (59,"spatial.xarray_min",MONTHLY,"min"),
])
def test_real_coarse_statistics_are_not_unverified_station_values(ordinal,a,b,kind):
    from test_batch017_sampled_station_histories import center_mean_fixture, proposed
    app,hist,gauge,geometry=center_mean_fixture()
    p=UnifiedAlgorithmPipeline(REG)
    upstream=dict(id="coarse",algorithm=a,parents=["source:0"],parameters={})
    def context(ds):
        return replace(runtime(ds,gauge,hist,target_grid=geometry),target_lat=tuple(geometry.lat.values),
                       target_lon=tuple(geometry.lon.values))
    da=p.run_graph(context(app),dict(nodes=[upstream],output="coarse"),auto_bridge=False).data.dataset
    assert da[VAR].shape==(42,3,3) and da[VAR].attrs["spatial_semantics"]=="cell_"+kind
    group=app[VAR].values[:,2:4,2:4]
    oracle=getattr(np,kind)(group,axis=(1,2))
    np.testing.assert_allclose(da[VAR].values[:,1,1],oracle,rtol=0,atol=1e-10)
    snapshot=app.copy(deep=True)
    point=np.argsort(group[7].ravel())[1 if kind=="median" else 0]
    y,x=np.unravel_index(point,(2,2))
    snapshot[VAR].values[7,2+y,2+x]+=.01
    new=p.run_graph(context(snapshot),dict(nodes=[upstream],output="coarse"),auto_bridge=False).data.dataset
    d=(new[VAR]-da[VAR]).values
    assert np.count_nonzero(abs(d)>1e-10)==1
    assert d[7,1,1]==pytest.approx(.005 if kind=="median" else .01)
    f,_=artifact(da,"honest-coarse-"+kind+".nc",VAR)
    with xr.open_dataset(BytesIO(f[1])) as verified:
        np.testing.assert_array_equal(verified[VAR],da[VAR])
    with pytest.raises(ValueError,match="single-source|reviewed"):
        p.run_graph(context(app),proposed(a,b),auto_bridge=False)
