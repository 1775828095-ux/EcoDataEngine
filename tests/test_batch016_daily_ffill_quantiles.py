"""Exact bounded prior replay for 3 forward-fill calibration routes."""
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
from test_batch006_bilinear_quantile_replay import data as thermal, VAR as TEMP, ctx as thermal_context
from test_batch009_station_affine_history import VAR, REG
from test_batch010_station_ratio_and_daily_scaling import configure_desktop,daily_scaling_context
from test_batch011_unit_affine_daily_dqm import dqm_fixture,fit_graph

FFILL="reconstruction.daily_ffill"
LINEAR="reconstruction.daily_linear"
CASES=[(15,"bias.xsdba_qdm"),(35,"bias.xsdba_dqm"),(95,"bias.xsdba_eqm")]
WEIGHT="fusion.primary_weighted_mean"


def expect_ffill(ds):
    copied=ds[VAR].copy(deep=True)
    copied.values[:,0,0]=pd.Series(copied.values[:,0,0]).ffill().values
    return copied

def declared_q(b,replay=True,a=FFILL):
    return fit_graph(a,b,replay=replay,b_options=dict(nquantiles=10,adjustment_kind="+"))

def actual_quantile(app,hist,gauge,b):
    return UnifiedAlgorithmPipeline(REG).run_graph(daily_scaling_context(app,hist,gauge),declared_q(b),
                                                   auto_bridge=False,allow_method_replanning=False)

def standalone_reproduced(app,hist,gauge,b):
    independent_model=app.assign({VAR:expect_ffill(app)})
    ctx=replace(daily_scaling_context(app,hist,gauge),sources=(EcoDataBundle(independent_model),),
        parameters=dict(historical_simulation=expect_ffill(hist).assign_attrs(split="train"),
                        training_reference=gauge[VAR].assign_attrs(split="train")))
    g=dict(nodes=[dict(id="quantile",algorithm=b,parents=["source:0"],parameters=dict(nquantiles=10,adjustment_kind="+"))],
           output="quantile")
    return UnifiedAlgorithmPipeline(REG).run_graph(ctx,g,auto_bridge=False).data.dataset


@pytest.mark.parametrize("ordinal,b",CASES)
def test_actual_daily_ffill_replays_same_earlier_station_then_quantile(ordinal,b,tmp_path):
    app,hist,gauge,held=dqm_fixture()
    standard=actual_quantile(app,hist,gauge,b)
    ds=standard.data.dataset
    proof=standard.report["resource_preparation"]["prior_graph_replay"]
    expected=standalone_reproduced(app,hist,gauge,b)
    assert float(abs(ds[VAR]-expect_ffill(app)).max())>.2
    assert np.isfinite(ds[VAR]).all() and float(ds[VAR].min())>0
    np.testing.assert_allclose(ds[VAR],expected[VAR],rtol=0,atol=1e-10)
    assert ds[VAR+"__recovered"].values[:,0,0].nonzero()[0].tolist()==[3,35]
    assert ds.attrs["bias_adjustment_applied"]==b
    last=proof[f"daily_ffill_{b.removeprefix('bias.xsdba_')}"]
    assert proof["operations"]==[FFILL] and proof["training_records"]==730
    assert last["historical_recovered_count"]==4 and last["application_recovered_count"]==2
    assert last["independent_measurements_unmodified"] and not proof["used_application_values_for_fitting"]
    assert last["previous_original_model_day_verified"]
    # A alters only day 2 and its forward-filled copy day 3; a quantile
    # adjustment may also alter ranks at other dates at the same station.
    raw=app.copy(deep=True);raw[VAR].values[2,0,0]+=.85
    r2=actual_quantile(raw,hist,gauge,b).data.dataset
    expected2=standalone_reproduced(raw,hist,gauge,b)
    np.testing.assert_allclose(r2[VAR],expected2[VAR],rtol=0,atol=1e-10)
    assert abs(float(r2[VAR].values[3,0,0]-ds[VAR].values[3,0,0]))>.2
    assert float(expect_ffill(app).values[3,0,0])==float(app[VAR].values[2,0,0])
    assert not np.isclose(float(expect_ffill(app).values[3,0,0]),
                          .5*float(app[VAR].values[2,0,0]+app[VAR].values[4,0,0]))
    scan,row=configure_desktop(tmp_path,dict(app=app,hist=hist,gauge=gauge,held=held),
                               declared_q(b,replay=False),reference=True)
    field_workflows.verify(scan,[row]);assert row["field_trial_passed"],row["field_trials"]
    lock=scan["_workflow_sample_locks"][(row["task"],VAR)]
    assert len(lock.days)==9 and all(set(lock.days).isdisjoint(days) for days in scan["_workflow_development_days"].values())
    final=field_workflows.selected_result(scan,row)
    report=final["original_report"][0]
    assert report["formal_acceptance"]["score"]["pairs"]==9
    with xr.open_dataset(BytesIO(final["files"][0][1])) as data:
        np.testing.assert_allclose(data[VAR],ds[VAR],rtol=0,atol=1e-10)
        np.testing.assert_array_equal(data.time_bounds.values,app.time_bounds.values)


@pytest.mark.parametrize("bad,reason",[
    ("leading","short interior|finite"),("trailing","short interior"),("multi_day","short interior"),
    ("historical_overlap","before the original"),("time_gap","consecutive"),
    ("only_short_history","complete earlier year"),("gauges_were_filled","Recovered values"),
    ("wrong_station","support coordinates"),("stale_pair","same-prefix"),("different_eqm_nearest","approved"),
    ("negative_dqm","nonnegative precipitation output"),("too_much_recovered","reconstructed fraction"),
    ("untested_multiplicative","additive quantile adjustment"),
])
def test_forward_fill_quantile_never_uses_long_leading_held_or_false_evidence(bad,reason):
    app,hist,gauge,_=dqm_fixture()
    b=CASES[1][1]
    if bad=="leading": app[VAR].values[:1]=np.nan
    if bad=="trailing":hist[VAR].values[-1:]=np.nan
    if bad=="multi_day":hist[VAR].values[78:80]=np.nan
    if bad=="historical_overlap":gauge=gauge.assign_coords(time=app.time.values[0]+np.arange(gauge.sizes["time"])*np.timedelta64(1,"D"))
    if bad=="time_gap":
        dates=np.arange(hist.sizes["time"]);hist=hist.isel(time=dates[dates!=110]);gauge=gauge.isel(time=dates[dates!=110])
    if bad=="only_short_history":
        hist=hist.isel(time=slice(0,100));gauge=gauge.isel(time=slice(0,100))
    if bad=="gauges_were_filled":
        gauge[VAR+"__recovered"]=xr.zeros_like(gauge[VAR],dtype="uint8")
        gauge[VAR+"__recovered"].values[7,0,0]=1
    if bad=="wrong_station":gauge=gauge.assign_coords(lon=gauge.lon+.017)
    if bad=="too_much_recovered":hist[VAR].values[11:410:7,0,0]=np.nan
    if bad=="negative_dqm":
        app[VAR].values[:]*=.055
        gauge[VAR].values[:]*=.2
    ctx=daily_scaling_context(app,hist,gauge)
    if bad=="stale_pair":
        earlier=expect_ffill(hist).assign_attrs(split="train")
        ctx=replace(ctx,parameters=dict(historical_simulation=earlier,training_reference=gauge[VAR].assign_attrs(split="train")))
        g=declared_q(b,replay=False)
    elif bad=="different_eqm_nearest":
        g=declared_q(CASES[2][1],a="reconstruction.daily_nearest")
    else:g=declared_q(b)
    if bad=="untested_multiplicative":g["nodes"][-1]["parameters"]["adjustment_kind"]="*"
    with pytest.raises(ValueError,match=reason):
        UnifiedAlgorithmPipeline(REG).run_graph(ctx,g,auto_bridge=False)

def test_23_independent_two_grid_weighted_same_history_is_not_relabelled_unfused_for_qdm():
    a=thermal("2025-06-01",42,"application")
    h=thermal("2023-06-01",70,"historical_simulation")
    def different(ds):
        other=ds.copy(deep=True)
        j=np.arange(ds.sizes["time"],dtype=float)
        yy,xx=np.meshgrid(ds.lat.values-30.,ds.lon.values-110.,indexing="ij")
        other[TEMP].values[:]=282.7+.58*np.sin(j[:,None,None]*.35)+.45*yy[None]+.48*xx[None]
        other.attrs["source_id"]="independent-other-forecast"
        return other
    s=different(a);h2=different(h)
    ref=h.copy(deep=True)
    r=np.arange(h.sizes["time"],dtype=float)
    yy,xx=np.meshgrid(h.lat.values-30.,h.lon.values-110.,indexing="ij")
    ref[TEMP].values[:]=284.+.86*np.sin(r[:,None,None]*.35+.1)+.57*yy[None]+.33*xx[None]
    ref.attrs.update(source_id="independent-retained-measured-grid",ecodata_resource_role="training_reference",
                     ecodata_resource_provenance="measured")
    op=dict(id="weighted",algorithm=WEIGHT,parents=["source:0","source:1"],parameters=dict(primary_index=0,primary_share=.7))
    engine=UnifiedAlgorithmPipeline(REG)
    def ctx(left,right,**kw):return replace(thermal_context(left,**kw),sources=(EcoDataBundle(left),EcoDataBundle(right)))
    def weight(left,right):
        return engine.run_graph(ctx(left,right),dict(nodes=[op],output="weighted"),auto_bridge=False).data.dataset
    current,old=weight(a,s),weight(h,h2)
    assert current.attrs["fusion_method"]=="declared_primary_weighted_mean" and old.attrs["fusion_method"]=="declared_primary_weighted_mean"
    np.testing.assert_allclose(current[TEMP].values,.7*a[TEMP].values+.3*s[TEMP].values,rtol=0,atol=1e-10)
    np.testing.assert_allclose(old[TEMP].values,.7*h[TEMP].values+.3*h2[TEMP].values,rtol=0,atol=1e-10)
    raw=s.copy(deep=True);raw[TEMP].values[7,2,2]+=2.
    effect=(weight(a,raw)[TEMP]-current[TEMP]).values
    assert np.count_nonzero(abs(effect)>1e-10)==1 and effect[7,2,2]==pytest.approx(.6)
    f,_=artifact(current,"weighted-two-raw-histories-without-false-lineage.nc",TEMP)
    with xr.open_dataset(BytesIO(f[1])) as o:
        assert o.attrs["fusion_method"]=="declared_primary_weighted_mean"
        np.testing.assert_allclose(o[TEMP].values,current[TEMP].values)
    b=dict(id="adjust",algorithm=CASES[0][1],parents=["weighted"],parameters=dict(nquantiles=10))
    with pytest.raises(ValueError,match="does not describe this source/distribution"):
        engine.run_graph(ctx(a,s,calibration_source_id=current.attrs["source_id"],
                 training_reference=ref[TEMP].assign_attrs(split="train"),historical_simulation=old[TEMP].assign_attrs(split="train")),
                 dict(nodes=[op,b],output="adjust"),auto_bridge=False)
    b["parameters"]["replay_training_prefix"]=True
    with pytest.raises(ValueError,match="single-source upstream chain"):
        engine.run_graph(ctx(a,s,prior_resources=dict(historical_simulation=h,training_reference=ref)),
                 dict(nodes=[op,b],output="adjust"),auto_bridge=False)
