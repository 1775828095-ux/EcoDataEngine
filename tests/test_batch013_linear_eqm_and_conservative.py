"""Batch 13: exact daily EQM and deliberate area/duplicate scientific stops."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.station_series import station_target_from_dataset
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop import field_workflows
from ecodata.desktop.pair_processing import artifact
from test_batch009_station_affine_history import VAR,REG,SIM
from test_batch010_station_ratio_and_daily_scaling import configure_desktop,daily_scaling_context
from test_batch011_unit_affine_daily_dqm import dqm_fixture,fit_graph,repaired,DQM,LINEAR,AFFINE
from test_workflow_prior_gap49 import rain, VAR as RAIN_VAR
from test_workflow_station_series import dataset

EQM="bias.xsdba_eqm"
MONTHLY="bias.prior_series_monthly_ratio"
CONSERVATIVE="spatial.regrid.conservative"

def linear_eqm_graph(replay=True,first=LINEAR):
    return fit_graph(first,EQM,replay=replay,b_options=dict(nquantiles=10,adjustment_kind="+"))

def _actual_eqm(app,hist,gauge):
    return UnifiedAlgorithmPipeline(REG).run_graph(daily_scaling_context(app,hist,gauge),linear_eqm_graph(),
                                                   auto_bridge=False,allow_method_replanning=False)

def test_89_daily_linear_eqm_uses_two_year_early_replay_and_scanner_lock(tmp_path):
    app,hist,gauge,held=dqm_fixture()
    result=_actual_eqm(app,hist,gauge)
    normal=result.data.dataset
    assert np.isfinite(normal[VAR]).all() and float(normal[VAR].min())>0
    assert normal[VAR+"__recovered"].values[:,0,0].nonzero()[0].tolist()==[3,35]
    assert float(abs(normal[VAR]-repaired(app)).max())>.2
    proof=result.report["resource_preparation"]["prior_graph_replay"]
    assert proof["operations"]==[LINEAR] and proof["training_records"]==730
    assert proof["daily_linear_eqm"]["historical_recovered_count"]==4
    assert proof["daily_linear_eqm"]["application_recovered_count"]==2
    assert proof["daily_linear_eqm"]["independent_measurements_unmodified"]
    assert not proof["used_application_values_for_fitting"]
    alt=app.copy(deep=True);alt[VAR].values[2,0,0]+=.9
    modified=_actual_eqm(alt,hist,gauge).data.dataset
    assert abs(float(modified[VAR].values[3,0,0]-normal[VAR].values[3,0,0]))>.1
    expected=UnifiedAlgorithmPipeline(REG).run_graph(
        replace(daily_scaling_context(app,hist,gauge),
          sources=(EcoDataBundle(app.assign({VAR:repaired(app)})),),
          parameters=dict(training_reference=gauge[VAR].assign_attrs(split="train"),
                          historical_simulation=repaired(hist).assign_attrs(split="train"))),
        dict(nodes=[dict(id="independent",algorithm=EQM,parents=["source:0"],parameters=dict(nquantiles=10,adjustment_kind="+"))],
             output="independent"),auto_bridge=False).data.dataset
    np.testing.assert_allclose(normal[VAR].values,expected[VAR].values,rtol=0,atol=1e-10)
    scan,row=configure_desktop(tmp_path,dict(app=app,hist=hist,gauge=gauge,held=held),linear_eqm_graph(replay=False),
                               reference=True)
    field_workflows.verify(scan,[row]);assert row["field_trial_passed"],row["field_trials"]
    lock=scan["_workflow_sample_locks"][(row["task"],VAR)]
    assert len(lock.days)==9 and all(set(lock.days).isdisjoint(dates) for dates in scan["_workflow_development_days"].values())
    final=field_workflows.selected_result(scan,row)
    report=final["original_report"][0]
    assert report["formal_acceptance"]["score"]["status"]=="scored"
    assert report["formal_acceptance"]["score"]["pairs"]==9
    with xr.open_dataset(BytesIO(final["files"][0][1])) as out:
        np.testing.assert_allclose(out[VAR],normal[VAR],rtol=0,atol=1e-10)
        np.testing.assert_array_equal(out.time_bounds.values,app.time_bounds.values)

@pytest.mark.parametrize("bad,reason",[
   ("wrong_method","approved"),("no_replay","same-prefix"),("gauge_in_application","before the original"),
   ("short","complete earlier year"),("measured_filled","Recovered values"),
   ("negative_output","nonnegative precipitation output"),("wrong_position","support coordinates"),
])
def test_89_fail_closed_without_exact_independence_or_physical_output(bad,reason):
    app,hist,gauge,_=dqm_fixture()
    ctx=daily_scaling_context(app,hist,gauge)
    if bad=="wrong_method":
        g=linear_eqm_graph(first="reconstruction.daily_nearest")
        with pytest.raises(ValueError,match=reason):
            UnifiedAlgorithmPipeline(REG).run_graph(ctx,g,auto_bridge=False)
        return
    if bad=="no_replay":
        ctx=replace(ctx,parameters=dict(training_reference=gauge[VAR].assign_attrs(split="train"),
                                        historical_simulation=repaired(hist).assign_attrs(split="train")))
        with pytest.raises(ValueError,match=reason):
            UnifiedAlgorithmPipeline(REG).run_graph(ctx,linear_eqm_graph(replay=False),auto_bridge=False)
        return
    if bad=="gauge_in_application":
        gauge=gauge.assign_coords(time=app.time.values[0]+np.arange(gauge.sizes["time"])*np.timedelta64(1,"D"))
    if bad=="short":hist,gauge=(d.isel(time=slice(0,70)) for d in (hist,gauge))
    if bad=="measured_filled":
        gauge[VAR+"__recovered"]=xr.zeros_like(gauge[VAR],dtype="uint8")
        gauge[VAR+"__recovered"].values[7,0,0]=1
    if bad=="negative_output":
        app[VAR].values[:]*=.055
        gauge[VAR].values[:]*=.2
    if bad=="wrong_position":gauge=gauge.assign_coords(lon=gauge.lon+.002)
    with pytest.raises(ValueError,match=reason):
        _actual_eqm(app,hist,gauge)

@pytest.mark.parametrize("ordinal,a,b",[(64,MONTHLY,DQM),(79,DQM,MONTHLY)])
def test_real_monthly_ratio_and_dqm_are_independent_alternatives_not_serial(ordinal,a,b):
    app,hist,gauge,_=dqm_fixture()
    app=app.assign({VAR:repaired(app)})
    early=repaired(hist)
    mont=(gauge[VAR].groupby("time.month").sum()/early.groupby("time.month").sum()).squeeze(("lat","lon"),drop=True)
    state=xr.Dataset({"monthly_ratio":mont},attrs=dict(calibration_source_id=SIM,training_end=str(hist.time.values[-1])))
    cfg=dict(training_reference=gauge[VAR].assign_attrs(split="train"),historical_simulation=early.assign_attrs(split="train"),
             fitted_state=state)
    ctx=replace(daily_scaling_context(app,hist,gauge),parameters=cfg)
    p=UnifiedAlgorithmPipeline(REG)
    def step(oid,alg,src):
        return dict(id=oid,algorithm=alg,parents=[src],parameters=dict(nquantiles=10,adjustment_kind="+") if alg==DQM else {})
    for alg,marker in ((DQM,"bias_adjustment_applied"),(MONTHLY,"calibration_signature")):
        run=p.run_graph(ctx,dict(nodes=[step("standalone",alg,"source:0")],output="standalone"),auto_bridge=False)
        ds=run.data.dataset
        assert ds.attrs[marker]==alg.removeprefix("bias.") if alg==MONTHLY else ds.attrs[marker]==alg
        assert np.isfinite(ds[VAR]).all() and float(abs(ds[VAR]-app[VAR]).max())>.2
    with pytest.raises(ValueError,match="second bias correction"):
        p.run_graph(ctx,dict(nodes=[step("first",a,"source:0"),step("last",b,"first")],output="last"),auto_bridge=False)

def test_44_actual_conservative_cell_mean_is_not_a_verified_point_affine_site(tmp_path):
    fine=([30.,30.2,30.4,30.6],[110.,110.2,110.4,110.6])
    coarse=([30.1,30.5],[110.1,110.5])
    length=24
    trend=3.+np.arange(length)*.1
    vals=trend[:,None,None]+np.asarray([[0.1,0.4,0.7,1.4],[0.9,1.5,1.8,1.9],
                                      [0.2,0.7,0.9,1.5],[0.5,1.8,2.1,2.7]])
    raw=rain("2025-03-01",length,fine,vals)
    target=xr.Dataset(coords=dict(lat=coarse[0],lon=coarse[1]),attrs=dict(crs="EPSG:4326"))
    app,hist,gauge,_=dqm_fixture()
    app=app.assign({VAR:repaired(app)})
    p=UnifiedAlgorithmPipeline(REG)
    slope,offset=np.polyfit(repaired(hist).values[:,0,0],gauge[VAR].values[:,0,0],1)
    fitted=xr.Dataset(dict(affine_slope=xr.DataArray(slope),affine_intercept=xr.DataArray(offset)),
        attrs=dict(calibration_source_id=SIM,training_end=str(hist.time.values[-1])))
    site=p.run_graph(replace(daily_scaling_context(app,hist,gauge),parameters=dict(fitted_state=fitted)),
          dict(nodes=[dict(id="site",algorithm=AFFINE,parents=["source:0"],parameters={})],output="site"),
          auto_bridge=False).data.dataset
    assert site.attrs["calibration_signature"]=="prior_series_affine"
    ctx=replace(daily_scaling_context(raw,raw,gauge),variable=RAIN_VAR,target_lat=coarse[0],target_lon=coarse[1],
                parameters=dict(target_grid=target))
    a=dict(id="area",algorithm=CONSERVATIVE,parents=["source:0"],parameters={})
    product=p.run_graph(ctx,dict(nodes=[a],output="area"),auto_bridge=False).data.dataset
    assert product[RAIN_VAR].shape==(24,2,2) and np.isfinite(product[RAIN_VAR]).all()
    assert product.attrs["spatial_regridding_method"]=="conservative"
    assert product[RAIN_VAR].attrs["spatial_semantics"]=="cell_mean"
    assert product[RAIN_VAR].values[0,0,0]==pytest.approx(float(vals[0,:2,:2].mean()),abs=.003)
    dst,_=artifact(product,"verified-conservative-cell-not-station.nc",RAIN_VAR)
    with xr.open_dataset(BytesIO(dst[1])) as out:
        np.testing.assert_allclose(out[RAIN_VAR].values,product[RAIN_VAR].values)
        np.testing.assert_array_equal(out.time_bounds.values,raw.time_bounds.values)
    marker=dataset("D",2,daily=True,station=True,measured=True).rename({VAR:RAIN_VAR})
    context=replace(ctx,parameters={**ctx.parameters,"verified_station_target":station_target_from_dataset(marker,RAIN_VAR)})
    bridge=dict(id="station",algorithm="bridge.station_series",parents=["area"],parameters=dict(series_kind="daily_precipitation"))
    b=dict(id="bias",algorithm=AFFINE,parents=["station"],parameters=dict(replay_training_prefix=True))
    with pytest.raises(ValueError,match="approved|reviewed"):
        p.run_graph(context,dict(nodes=[a,bridge,b],output="bias"),auto_bridge=False)
    with pytest.raises(ValueError,match="conservative areal product"):
        p.run_graph(context,dict(nodes=[a,bridge],output="station"),auto_bridge=False)


def test_4_distinct_same_epoch_geometry_then_dynamic_uses_only_explicit_train_rows():
    import pandas as pd
    from ecodata.algorithms.contracts import AlgorithmContext

    field="temperature"
    lat=31.+.13*np.arange(8)
    lon=110.+.12*np.arange(8)
    y,x=np.meshgrid(lat,lon,indexing="ij")
    z=283.+.75*(y-31.)+.99*(x-110.)+.25*(x-110.)*(y-31.)
    date=np.datetime64("2025-06-13T12:00:00")
    raw=xr.Dataset({field:(("lat","lon"),z,dict(spatial_semantics="grid_estimate",units="K",
                               physical_variable="air_temperature",temporal_semantics="instantaneous",data_kind="continuous"))},
                   coords=dict(lat=lat,lon=lon,time=date),
                   attrs=dict(crs="EPSG:4326",source_role="model_estimate",source_id="same-epoch-forecast-13-4",time_basis="UTC"))
    raw.time.attrs["timezone"]="UTC"
    i,j=np.meshgrid(np.arange(1,8),np.arange(1,8),indexing="ij")
    i,j=i.ravel(),j.ravel()
    sel_y,sel_x=lat[i],lon[j]
    locator=xr.Dataset(coords=dict(point=np.arange(len(i)),lat=("point",sel_y),lon=("point",sel_x)),
                       attrs=dict(crs="EPSG:4326",source_id="independent-location-survey-13-4",source_role="surveyed_geometry"))
    measured=284.7+1.16*(sel_x-110.)+1.02*(sel_y-31.)+.09*np.cos(np.arange(len(i))*.9)
    rows=pd.DataFrame(dict(station_id=[f"verified-{k}" for k in range(len(i))],latitude=sel_y,longitude=sel_x,
        value=measured,unit="K",time=np.repeat(date,len(i)),qc_flag="VALID",
        split=["train"]*(len(i)-1)+["holdout"],source_id="independent-same-epoch-measured-13-4"))
    p=UnifiedAlgorithmPipeline(REG)
    a=dict(id="sample",algorithm="bridge.grid_to_points",parents=["source:0","source:1"],parameters=dict(method="linear"))
    b=dict(id="calibrate",algorithm="bias.dynamic_regime",parents=["sample"],parameters={})
    def run(model,measurements,nodes,output):
        ctx=AlgorithmContext((EcoDataBundle(model),EcoDataBundle(locator)),field,"continuous",observations=measurements)
        return p.run_graph(ctx,dict(nodes=nodes,output=output),auto_bridge=False,allow_method_replanning=False)
    left=run(raw,rows,[a],"sample").data.dataset
    np.testing.assert_allclose(left[field].values,z[i,j],rtol=0,atol=1e-10)
    result=run(raw,rows,[a,b],"calibrate")
    final=result.data.dataset
    assert final[field].shape==(49,) and np.isfinite(final[field]).all()
    assert final.attrs["bias_adjustment_applied"]=="bias.dynamic_regime"
    assert final.time.values==date
    assert [x["algorithm"] for x in result.report["graph"]["nodes"]]==["bridge.grid_to_points","bias.dynamic_regime"]
    assert float(abs(final[field]-left[field]).max())>.3
    hidden=rows.copy(deep=True)
    hidden.loc[hidden.split=="holdout","value"]+=1000
    ignored=run(raw,hidden,[a,b],"calibrate").data.dataset
    np.testing.assert_allclose(ignored[field].values,final[field].values,rtol=0,atol=1e-12)
    modified=raw.copy(deep=True);modified[field].values[i[-1],j[-1]]+=.33
    changed=run(modified,rows,[a,b],"calibrate").data.dataset
    difference=changed[field].values-final[field].values
    assert np.flatnonzero(abs(difference)>1e-10).tolist()==[48] and abs(difference[48])>.15
    file,_=artifact(final,"dynamic-on-retained-trained-snapshot.nc",field)
    with xr.open_dataset(BytesIO(file[1])) as reopened:
        np.testing.assert_allclose(reopened[field].values,final[field].values)
        assert reopened.time.values==date
