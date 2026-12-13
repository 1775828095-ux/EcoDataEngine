"""Batch15: actual full-year station ratios and genuine weighted/duplicate witnesses."""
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
from test_batch006_bilinear_quantile_replay import data as therm_data, VAR as TEMP, SIM as THERM_SIM, ctx as therm_context
from test_batch009_station_affine_history import fixture, VAR, REG, SIM, runtime, assembled, expected_parent
from test_batch010_station_ratio_and_daily_scaling import configure_desktop,daily_scaling_context
from test_batch011_unit_affine_daily_dqm import dqm_fixture,repaired

MONTHLY="bias.prior_series_monthly_ratio"
SCALING="bias.xsdba_scaling"
WEIGHTING="fusion.primary_weighted_mean"
CASES=[(23,"spatial.regrid.nearest"),(67,"spatial.nearest")]


def monthly_fixture():
    app,hist,gauge,_=fixture()
    days=pd.date_range("2022-01-01",periods=730)
    def long(template,gauge=False):
        out=template.drop_vars("time_bounds").isel(time=np.zeros(len(days),dtype=int)).assign_coords(time=days).copy(deep=True)
        i=np.arange(len(days),dtype=float)
        data=out[VAR].values
        a=(.85*np.sin(i*.27)+.62*np.cos(i*.13)+.019*i)[:,None,None]
        if gauge:a=(.88*np.sin(i*.29+.18)+.71*np.cos(i*.14)+.021*i)[:,None,None]
        data[:] += a
        if gauge:data[:] *= (1.04+.014*np.arange(1,13,dtype=float)[days.month-1])[:,None,None]
        out["time_bounds"]=(("time","bounds"),np.column_stack([days.values,(days+pd.Timedelta(days=1)).values]))
        out.time.attrs.update(time_basis="UTC",bounds="time_bounds")
        out.time.encoding["units"]=out.time_bounds.encoding["units"]="days since 2000-01-01"
        return out
    return app,long(hist),long(gauge,True)

def monthly_graph(a,replay=True,bridge=True):
    g=assembled(a,replay=replay,with_bridge=bridge)
    g["nodes"][-1]["algorithm"]=MONTHLY
    return g

def expected_monthly(app,hist,gauge,a):
    raw=expected_parent(hist,a);obs=gauge[VAR].values[:,0,0]
    months=hist.time.dt.month.values
    factors=np.array([obs[months==i].sum()/raw[months==i].sum() for i in range(1,13)])
    return expected_parent(app,a)*factors[app.time.dt.month.values-1],factors

@pytest.mark.parametrize("ordinal,a",CASES)
def test_exact_modern_and_legacy_nearest_monthly_ratio(ordinal,a,tmp_path):
    app,hist,gauge=monthly_fixture()
    p=UnifiedAlgorithmPipeline(REG);g=monthly_graph(a)
    result=p.run_graph(runtime(app,gauge,hist),g,auto_bridge=False,allow_method_replanning=False)
    out=result.data.dataset
    want,factors=expected_monthly(app,hist,gauge,a)
    np.testing.assert_allclose(out[VAR].values[:,0,0],want,rtol=0,atol=1e-10)
    assert np.all(factors>1) and len(np.unique(factors))==12
    proof=result.report["resource_preparation"]["prior_graph_replay"]
    assert proof["operations"]==[a,"bridge.station_series"]
    assert proof["training_records"]==730 and not proof["used_application_values_for_fitting"]
    assert proof["confirmed_calendar_months"]==list(range(1,13))
    assert out[VAR].attrs["spatial_semantics"]=="point_estimate" and out[VAR].attrs["source_role"]=="model_estimate"
    raw=app.copy(deep=True);raw[VAR].values[7,3,3]+=2.5
    altered=p.run_graph(runtime(raw,gauge,hist),g,auto_bridge=False).data.dataset
    diff=(altered[VAR]-out[VAR]).values[:,0,0]
    assert np.count_nonzero(abs(diff)>1e-10)==1 and diff[7]==pytest.approx(2.5*factors[2])
    ref=gauge.copy(deep=True)
    ref[VAR].values[ref.time.dt.month.values==3]*=1.04
    scaled=p.run_graph(runtime(app,ref,hist),g,auto_bridge=False).data.dataset
    active=app.time.dt.month.values==3
    np.testing.assert_allclose(scaled[VAR].values[:,0,0],want*np.where(active,1.04,1.),rtol=0,atol=1e-10)
    scan,row=configure_desktop(tmp_path,dict(app=app,hist=hist,gauge=gauge),monthly_graph(a,replay=False,bridge=False),geometry=True)
    assert [n["algorithm"] for n in row["graph"]["nodes"]]==[a,"bridge.station_series",MONTHLY]
    field_workflows.verify(scan,[row]);assert row["field_trial_passed"],row["field_trials"]
    lock=scan["_workflow_sample_locks"][(row["task"],VAR)]
    assert len(lock.days)==9 and all(set(lock.days).isdisjoint(days) for days in scan["_workflow_development_days"].values())
    final=field_workflows.selected_result(scan,row)
    assert final["original_report"][0]["formal_acceptance"]["score"]["status"]=="not_scored"
    with xr.open_dataset(BytesIO(final["files"][0][1])) as verified:
        np.testing.assert_allclose(verified[VAR].values[:,0,0],want,rtol=0,atol=1e-10)
        np.testing.assert_array_equal(verified.time_bounds.values,app.time_bounds.values)

@pytest.mark.parametrize("bad,reason",[
   ("two_per_month","complete earlier UTC calendar year"),("partial_year","complete earlier UTC calendar year"),
   ("missing_month","complete earlier UTC calendar year"),("zero_gauge","positive"),
   ("stale","pre-fitted state"),("no_replay","same-prefix"),
   ("wrong_position","same station|support coordinates"),("other_grid_method","approved"),
])
def test_monthly_site_replay_fails_closed(bad,reason):
    app,hist,gauge=monthly_fixture()
    a=CASES[0][1]
    p=UnifiedAlgorithmPipeline(REG)
    if bad=="two_per_month":
        take=np.flatnonzero(hist.time.dt.day.values<=2)
        hist,gauge=(d.isel(time=take) for d in (hist,gauge))
    if bad=="partial_year":hist,gauge=(d.isel(time=slice(30,365)) for d in (hist,gauge))
    if bad=="missing_month":
        indx=np.flatnonzero(hist.time.dt.month.values!=4)
        hist,gauge=(d.isel(time=indx) for d in (hist,gauge))
    if bad=="zero_gauge":gauge[VAR].values[gauge.time.dt.month.values==2]=0.
    kwargs={}
    if bad=="stale":
        kwargs["fitted_state"]=xr.Dataset({"monthly_ratio":("month",np.ones(12))},coords=dict(month=np.arange(1,13)),
          attrs=dict(calibration_source_id=SIM,training_end="2024-01-01"))
    if bad=="wrong_position":
        kwargs["verified_station_target"]=runtime(app,gauge).parameters["verified_station_target"]
        gauge=gauge.assign_coords(lon=gauge.lon+.015)
    if bad=="other_grid_method":a="spatial.xarray_max"
    with pytest.raises(ValueError,match=reason):
        p.run_graph(runtime(app,gauge,hist,**kwargs),monthly_graph(a,replay=bad!="no_replay"),auto_bridge=False)

def test_31_real_monthly_ratio_and_scaling_protected_from_serial_double_calibration():
    app,hist,gauge,_=dqm_fixture()
    app=app.assign({VAR:repaired(app)})
    early=repaired(hist)
    ratios=(gauge[VAR].groupby("time.month").sum()/early.groupby("time.month").sum()).squeeze(("lat","lon"),drop=True)
    state=xr.Dataset({"monthly_ratio":ratios},attrs=dict(calibration_source_id=SIM,training_end=str(hist.time.values[-1])))
    cfg=dict(training_reference=gauge[VAR].assign_attrs(split="train"),historical_simulation=early.assign_attrs(split="train"),
             calibration_source_id=SIM,fitted_state=state)
    ctx=replace(daily_scaling_context(app,hist,gauge),parameters=cfg)
    p=UnifiedAlgorithmPipeline(REG)
    def step(oid,alg,src):
        return dict(id=oid,algorithm=alg,parents=[src],parameters=dict(adjustment_kind="+") if alg==SCALING else {})
    for alg,marker in ((SCALING,"bias_adjustment_applied"),(MONTHLY,"calibration_signature")):
        run=p.run_graph(ctx,dict(nodes=[step("standalone",alg,"source:0")],output="standalone"),auto_bridge=False)
        ds=run.data.dataset
        assert ds.attrs[marker]==(alg.removeprefix("bias.") if alg==MONTHLY else alg)
        assert np.isfinite(ds[VAR]).all() and float(abs(ds[VAR]-app[VAR]).max())>.2
    with pytest.raises(ValueError,match="second bias correction"):
        p.run_graph(ctx,dict(nodes=[step("first",MONTHLY,"source:0"),step("last",SCALING,"first")],output="last"),auto_bridge=False)

def test_55_true_two_modeled_grid_replays_are_not_allowed_to_erase_fusion_provenance():
    app=therm_data("2025-06-01",42,"application")
    old=therm_data("2023-06-01",70,"historical_simulation")
    # 2nd independent model source on exact same physical support, named from
    # the outset (not copied from actual algorithm output).
    def model2(template):
        t=np.arange(template.sizes["time"],dtype=float)
        f=template.copy(deep=True)
        y,x=np.meshgrid(f.lat.values-30,f.lon.values-110,indexing="ij")
        f[TEMP].values[:]=282.8+.67*np.sin(t[:,None,None]*.36)+.42*y[None]+.51*x[None]
        f.attrs["source_id"]="independent-second-forecast"
        return f
    auxiliary=model2(app);prior_aux=model2(old)
    i=np.arange(old.sizes["time"],dtype=float)
    gauge=old.copy(deep=True)
    y,x=np.meshgrid(gauge.lat.values-30,gauge.lon.values-110,indexing="ij")
    gauge[TEMP].values[:]=284.1+.76*np.sin(i[:,None,None]*.34+.19)+.55*y[None]+.34*x[None]
    gauge.attrs.update(source_id="independent-earlier-measured-mesh",ecodata_resource_role="training_reference",
                       ecodata_resource_provenance="measured")
    g=dict(id="weighted",algorithm=WEIGHTING,parents=["source:0","source:1"],
           parameters=dict(primary_index=0,primary_share=.7))
    p=UnifiedAlgorithmPipeline(REG)
    def ctx(left,right,**kw):
        return replace(therm_context(left,**kw),sources=(EcoDataBundle(left),EcoDataBundle(right)))
    def weights(u,v):
        return p.run_graph(ctx(u,v),dict(nodes=[g],output="weighted"),auto_bridge=False).data.dataset
    result=weights(app,auxiliary);earlier=weights(old,prior_aux)
    for u,v,mix in ((app,auxiliary,result),(old,prior_aux,earlier)):
        assert mix.attrs["fusion_method"]=="declared_primary_weighted_mean"
        np.testing.assert_allclose(mix[TEMP].values,.7*u[TEMP].values+.3*v[TEMP].values,rtol=0,atol=1e-10)
    shifted=auxiliary.copy(deep=True);shifted[TEMP].values[7,2,2]+=2.
    delta=(weights(app,shifted)[TEMP]-result[TEMP]).values
    assert np.count_nonzero(abs(delta)>1e-10)==1 and delta[7,2,2]==pytest.approx(.6)
    dst,_=artifact(result,"modeled-weighted-grid-with-retained-provenance.nc",TEMP)
    with xr.open_dataset(BytesIO(dst[1])) as out:
        np.testing.assert_allclose(out[TEMP].values,result[TEMP].values)
        assert out.attrs["fusion_method"]=="declared_primary_weighted_mean"
    earlier_matched=earlier[TEMP].assign_attrs(split="train")
    measured=gauge[TEMP].assign_attrs(split="train")
    x=dict(id="adjust",algorithm=SCALING,parents=["weighted"],parameters=dict(adjustment_kind="+"))
    # A historically generated mixture and independent matched reference are
    # not enough to authorize it today: the platform has no generic receipt
    # proving BOTH historic raw parents at this new bias edge.
    with pytest.raises(ValueError,match="Training pair does not describe this source/distribution"):
        p.run_graph(ctx(app,auxiliary,calibration_source_id=result.attrs["source_id"],
              training_reference=measured,historical_simulation=earlier_matched),
              dict(nodes=[g,x],output="adjust"),auto_bridge=False,allow_method_replanning=False)
    with pytest.raises(ValueError,match="single-source upstream chain"):
        p.run_graph(ctx(app,auxiliary,prior_resources=dict(training_reference=gauge,historical_simulation=old)),
              dict(nodes=[g,{**x,"parameters":{**x["parameters"],"replay_training_prefix":True}}],output="adjust"),
              auto_bridge=False,allow_method_replanning=False)
