"""Batch 14 exact history witnesses and protected reference checks."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from ecodata.desktop import field_workflows
from test_batch009_station_affine_history import fixture, VAR, REG, runtime, SIM
from test_batch010_station_ratio_and_daily_scaling import (
    configure_desktop, ratio_graph, expected_parent, RATIO, daily_scaling_context,
)
from test_batch011_unit_affine_daily_dqm import dqm_fixture, repaired
from test_batch012_units_and_point_scaling import (
    point_fixture, point_g, calibrate_ctx, sample_answer, exact_checked_point_history, TEMPERATURE, SITE_IDS,
)

MODERN="spatial.regrid.nearest"
QDM="bias.xsdba_qdm"
EQM="bias.xsdba_eqm"
FFILL="reconstruction.daily_ffill"
POINTS="bridge.grid_to_points"

def test_49_modern_nearest_to_station_ratio_replays_same_registered_alias(tmp_path):
    app,hist,gauge,_=fixture()
    p=UnifiedAlgorithmPipeline(REG)
    g=ratio_graph(spatial=MODERN)
    actual=p.run_graph(runtime(app,gauge,hist),g,auto_bridge=False,allow_method_replanning=False)
    ds=actual.data.dataset
    assert [x["algorithm"] for x in actual.report["graph"]["nodes"]]==[MODERN,"bridge.station_series",RATIO]
    factor=float(gauge[VAR].sum())/float(np.sum(expected_parent(hist,MODERN)))
    given=factor*expected_parent(app,MODERN)
    np.testing.assert_allclose(ds[VAR].values[:,0,0],given,rtol=0,atol=1e-10)
    evidence=actual.report["resource_preparation"]["prior_graph_replay"]
    assert evidence["operations"]==[MODERN,"bridge.station_series"] and evidence["training_records"]==70
    alt=app.copy(deep=True);alt[VAR].values[7,3,3]+=2.5
    changed=p.run_graph(runtime(alt,gauge,hist),g,auto_bridge=False).data.dataset
    dif=(changed[VAR]-ds[VAR]).values[:,0,0]
    assert np.flatnonzero(abs(dif)>1e-10).tolist()==[7] and dif[7]==pytest.approx(2.5*factor)
    earlier=gauge.copy(deep=True);earlier[VAR].values*=1.05
    differently=p.run_graph(runtime(app,earlier,hist),g,auto_bridge=False).data.dataset
    np.testing.assert_allclose(differently[VAR],ds[VAR]*1.05,rtol=0,atol=1e-10)
    wrong=gauge.assign_coords(lon=gauge.lon+.022)
    with pytest.raises(ValueError,match="same station|support coordinates"):
        p.run_graph(runtime(app,wrong,hist,**{"verified_station_target":runtime(app,gauge).parameters["verified_station_target"]}),
                    g,auto_bridge=False)
    scan,row=configure_desktop(tmp_path,dict(app=app,hist=hist,gauge=gauge),
          ratio_graph(replay=False,with_bridge=False,spatial=MODERN),geometry=True)
    assert [n["algorithm"] for n in row["graph"]["nodes"]]==[MODERN,"bridge.station_series",RATIO]
    field_workflows.verify(scan,[row]);assert row["field_trial_passed"],row["field_trials"]
    lock=scan["_workflow_sample_locks"][(row["task"],VAR)]
    assert len(lock.days)==9 and all(set(lock.days).isdisjoint(days) for days in scan["_workflow_development_days"].values())
    final=field_workflows.selected_result(scan,row)
    assert final["original_report"][0]["formal_acceptance"]["score"]["status"]=="not_scored"
    with xr.open_dataset(BytesIO(final["files"][0][1])) as current:
        np.testing.assert_allclose(current[VAR].values[:,0,0],given,rtol=0,atol=1e-10)
        np.testing.assert_array_equal(current.time_bounds.values,app.time_bounds.values)

def survey_qdm_fixture():
    app,hist,geo,gauge=point_fixture()
    past=pd.date_range("2022-01-01",periods=730)
    future=pd.DatetimeIndex(app.time.values)
    def redated(template,clock,measured=False):
        actual=template.drop_vars("time_bounds").isel(time=np.zeros(len(clock),int)).assign_coords(time=clock)
        actual=actual.copy(deep=True)
        i=np.arange(len(clock),dtype=float)
        base=actual[TEMPERATURE].values[0].copy()
        values=(.7*np.sin(i*.13)+.31*np.cos(i*.051)+.0015*i)
        if measured: values=1.19*np.sin(i*.131+.21)+.13*np.cos(i*.063)+.0020*i
        actual[TEMPERATURE].values[:]=base[None,...]+values.reshape(len(clock),*(1,)*base.ndim)
        actual["time_bounds"]=(("time","bounds"),np.column_stack([clock.values,(clock+pd.Timedelta(days=1)).values]))
        actual.time.attrs.update(time_basis="UTC",bounds="time_bounds")
        actual.time.encoding["units"]=actual.time_bounds.encoding["units"]="days since 2000-01-01"
        return actual
    hist=redated(hist,past);gauge=redated(gauge,past,True)
    latest=redated(gauge,future,True)
    latest.attrs=dict(crs="EPSG:4326",source_id="independent-formal-14-69",source_role="independent_validation",split="holdout")
    latest[TEMPERATURE].attrs=dict(latest[TEMPERATURE].attrs,split="holdout",source_role="independent_validation")
    return redated(app,future),hist,geo,gauge,latest

def qdm_g(replay=True,kind="+",sampler="linear",consumer=QDM):
    g=point_g(replay=replay)
    g["nodes"][0]["parameters"]={"method":sampler}
    g["nodes"][1]["algorithm"]=consumer
    g["nodes"][1]["parameters"].update(nquantiles=10,adjustment_kind=kind)
    return g

def manual_point_qdm(app,hist,geo,gauge):
    earlier=exact_checked_point_history(app,hist,geo,gauge)
    p=UnifiedAlgorithmPipeline(REG)
    return p.run_graph(calibrate_ctx(app,geo,
                  historical_simulation=earlier[TEMPERATURE].assign_attrs(split="train"),
                  training_reference=gauge[TEMPERATURE],calibration_source_id=app.attrs["source_id"]),
                  qdm_g(replay=False),auto_bridge=False)

def test_69_genuine_independent_survey_qdm_actual_registered_then_scanner(tmp_path):
    app,hist,geo,gauge,held=survey_qdm_fixture()
    stable_numeric=manual_point_qdm(app,hist,geo,gauge).data.dataset
    p=UnifiedAlgorithmPipeline(REG)
    priors=dict(historical_simulation=hist,training_reference=gauge)
    result=p.run_graph(calibrate_ctx(app,geo,prior_resources=priors),qdm_g(),auto_bridge=False)
    real=result.data.dataset
    assert real[TEMPERATURE].shape==(42,2) and np.isfinite(real[TEMPERATURE]).all()
    assert float(abs(real[TEMPERATURE].values-sample_answer(app)).max())>.1
    np.testing.assert_allclose(real[TEMPERATURE].values,stable_numeric[TEMPERATURE].values,rtol=0,atol=1e-10)
    assert real[TEMPERATURE].attrs["source_role"]=="model_estimate"
    proof=result.report["resource_preparation"]["prior_graph_replay"]
    assert proof["operations"]==[POINTS] and proof["training_records"]==730 and not proof["used_application_values_for_fitting"]
    assert proof["verified_survey_geometry"]["site_ids"]==SITE_IDS.tolist()
    assert proof["verified_survey_geometry"]["sampling_method"]=="linear"
    raw=app.copy(deep=True);raw[TEMPERATURE].values[7,1,1]+=2.5
    updated=p.run_graph(calibrate_ctx(raw,geo,prior_resources=priors),qdm_g(),auto_bridge=False).data.dataset
    expect=manual_point_qdm(raw,hist,geo,gauge).data.dataset
    np.testing.assert_allclose(updated[TEMPERATURE].values,expect[TEMPERATURE].values,rtol=0,atol=1e-10)
    impact=(updated[TEMPERATURE]-real[TEMPERATURE]).values
    assert impact[7,0]>.4
    np.testing.assert_allclose(impact[:,1],0.,rtol=0,atol=1e-10)
    from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources
    locator=geo.drop_vars("station_id").assign(surveyed_location_id=("point",SITE_IDS))
    for name,ds in dict(app=app,hist=hist,gauge=gauge,geometry=locator,held=held).items(): ds.to_netcdf(tmp_path/(name+".nc"))
    scan,_=Scanner().scan(tmp_path)
    ids, approved={},{}
    for i,row in enumerate(scan["rows"],1):
        name="surveyed_location_id" if row["name"]=="geometry.nc" else TEMPERATURE
        j,f=next((j,f) for j,f in enumerate(row["fields"],1) if f["name"]==name)
        fid=f"D{i}.F{j}";ids[row["name"]]=fid
        approved[fid]=dict(variable_name=name,header=f.get("original_header",name))
    proto=make_field_workflow_protocol(scan,{"fields":[ids[k] for k in ("app.nc","geometry.nc","held.nc")]},
                                      {"target_unit":"K"},approved)
    include_training_resources(scan,proto,approved)
    proposal=qdm_g(replay=False);proposal["nodes"][0]["parents"]=[ids["app.nc"],ids["geometry.nc"]]
    trial=field_workflow_option(dict(graph=proposal),dict(id="batch014-survey-qdm",field_workflow_protocol=proto))
    assert trial["automatic_connections"][-1]["fields"]==dict(historical_simulation=ids["hist.nc"],
                                                                training_reference=ids["gauge.nc"])
    field_workflows.verify(scan,[trial]);assert trial["field_trial_passed"],trial["field_trials"]
    lock=scan["_workflow_sample_locks"][(trial["task"],TEMPERATURE)]
    assert len(lock.days)==9 and all(set(lock.days).isdisjoint(d) for d in scan["_workflow_development_days"].values())
    final=field_workflows.selected_result(scan,trial)
    assert final["original_report"][0]["formal_acceptance"]["score"]["pairs"]==18
    with xr.open_dataset(BytesIO(final["files"][0][1])) as check:
        np.testing.assert_allclose(check[TEMPERATURE].values,real[TEMPERATURE].values,rtol=0,atol=1e-10)
        np.testing.assert_array_equal(check.station_id.values,SITE_IDS)
        np.testing.assert_array_equal(check.time_bounds.values,app.time_bounds.values)

@pytest.mark.parametrize("bad,why",[
   ("wrong_site","station IDs differ"),("offset_geo","point coordinates"),("short","complete earlier year"),
   ("temp_kind","additive"),("nearest","linear sampler"),("unapproved_consumer","single-source"),
   ("window_overlap","before the original"),("wrong_interval","24-hour|Time bounds"),("old_pair","same-survey"),
])
def test_69_uses_only_exact_verified_survey_qdm(bad,why):
    app,hist,geo,gauge,_=survey_qdm_fixture()
    kind="+";sampler="linear";consumer=QDM
    if bad=="wrong_site":gauge=gauge.assign_coords(station_id=("point",SITE_IDS[::-1]))
    if bad=="offset_geo":gauge=gauge.assign_coords(lon=gauge.lon+.02)
    if bad=="short":hist,gauge=(d.isel(time=slice(0,100)) for d in (hist,gauge))
    if bad=="temp_kind":kind="*"
    if bad=="nearest":sampler="nearest"
    if bad=="unapproved_consumer":consumer=EQM
    if bad=="window_overlap":gauge=gauge.assign_coords(time=app.time.values[0]+np.arange(gauge.sizes["time"])*np.timedelta64(1,"D"))
    if bad=="wrong_interval":gauge.time_bounds.values[:,1]-=np.timedelta64(2,"h")
    if bad=="old_pair":
        # Hand-prepared low-level execution is a separate existing API. Desktop
        # phase must request verified replay, not accept direct stale state.
        badparams={"historical_simulation":hist[TEMPERATURE], "training_reference":gauge[TEMPERATURE]}
    else: badparams={"prior_resources":dict(historical_simulation=hist,training_reference=gauge)}
    with pytest.raises(ValueError,match=why):
        UnifiedAlgorithmPipeline(REG).run_graph(calibrate_ctx(app,geo,**badparams),
                     qdm_g(kind=kind,sampler=sampler,consumer=consumer),auto_bridge=False)

def test_59_real_qdm_against_independent_gauge_then_ratio_remains_double_correction():
    from test_batch012_units_and_point_scaling import test_duplicate_adjustment_is_refused_after_true_same_precipitation_A_then_ratio as proof
    proof(59,QDM)

def test_91_exact_eqm_then_forward_fill_only_missing_model_values_and_protects_retained_observations():
    app,hist,gauge,_=dqm_fixture()
    p=UnifiedAlgorithmPipeline(REG)
    ctx=replace(daily_scaling_context(app,hist,gauge),parameters=dict(
        training_reference=gauge[VAR].assign_attrs(split="train"),
        historical_simulation=repaired(hist).assign_attrs(split="train")))
    a=dict(id="first",algorithm=EQM,parents=["source:0"],parameters=dict(nquantiles=10,adjustment_kind="+"))
    b=dict(id="last",algorithm=FFILL,parents=["first"],parameters={})
    before=p.run_graph(ctx,dict(nodes=[a],output="first"),auto_bridge=False).data.dataset
    full=p.run_graph(ctx,dict(nodes=[a,b],output="last"),auto_bridge=False,allow_method_replanning=False)
    ds=full.data.dataset
    assert ds.attrs["bias_adjustment_applied"]==EQM and np.isfinite(ds[VAR]).all()
    missing=np.isnan(before[VAR].values[:,0,0])
    assert np.flatnonzero(missing).tolist()==[3,35]
    outputs=ds[VAR].values[:,0,0]
    upstream=before[VAR].values[:,0,0]
    np.testing.assert_array_equal(outputs[~missing],upstream[~missing])
    np.testing.assert_array_equal(outputs[missing],upstream[[2,34]])
    assert ds[VAR+"__recovered"].values[:,0,0].nonzero()[0].tolist()==[3,35]
    changed=app.copy(deep=True);changed[VAR].values[2,0,0]+=.75
    different=p.run_graph(replace(ctx,sources=(EcoDataBundle(changed),)),
                         dict(nodes=[a,b],output="last"),auto_bridge=False).data.dataset
    expected=float(different[VAR].values[2,0,0]-ds[VAR].values[2,0,0])
    assert expected>.2
    assert float(different[VAR].values[3,0,0]-ds[VAR].values[3,0,0])==pytest.approx(expected)
    file,_=artifact(ds,"verified-prior-eqm-then-forward-fill.nc",VAR)
    with xr.open_dataset(BytesIO(file[1])) as out:
        np.testing.assert_array_equal(out[VAR].values,ds[VAR].values)
        np.testing.assert_array_equal(out.time_bounds.values,app.time_bounds.values)


def test_91_stable_catalogue_binds_only_earlier_reference_and_scores_locked_forward_fill(tmp_path):
    from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner

    app,hist,gauge,held=dqm_fixture()
    # Earlier raw simulation truly present for all hours; construct its known
    # synthetic values directly rather than fill its intentionally designed gaps.
    t=np.arange(hist.sizes["time"],dtype=float)
    hist[VAR].values[:,0,0]=12.+3*np.sin(t*.13)+.8*np.cos(t*.037)+.013*t
    cat=tmp_path/"earlier-authorized";cat.mkdir()
    active=tmp_path/"current";active.mkdir()
    hist.to_netcdf(cat/"original-model-history.nc")
    gauge.to_netcdf(cat/"independent-measured-history.nc")
    app.to_netcdf(active/"active.nc")
    held.to_netcdf(active/"locked-reference.nc")
    scan,_=Scanner().scan(active)
    scan["historical_resource_directory"]=str(cat)
    ids,approved={},{}
    for i,row in enumerate(scan["rows"],1):
        j,f=next((j,f) for j,f in enumerate(row["fields"],1) if f["name"]==VAR)
        ident=f"D{i}.F{j}";ids[row["name"]]=ident
        approved[ident]=dict(variable_name=VAR,header=f.get("original_header",VAR))
    proto=make_field_workflow_protocol(scan,{"fields":[ids["active.nc"],ids["locked-reference.nc"]]},
                                     {"target_unit":"mm/day"},approved)
    a=dict(id="first",algorithm=EQM,parents=[ids["active.nc"]],parameters=dict(nquantiles=10,adjustment_kind="+"))
    b=dict(id="last",algorithm=FFILL,parents=["first"],parameters={})
    row=field_workflow_option(dict(graph=dict(nodes=[a,b],output="last")),
                              dict(id="batch014-eqm-ffill-catalogue",field_workflow_protocol=proto))
    assert not row["resource_bindings"]
    field_workflows.verify(scan,[row]);assert row["field_trial_passed"],row["field_trials"]
    lock=scan["_workflow_sample_locks"][(row["task"],VAR)]
    assert len(lock.days)==9
    final=field_workflows.selected_result(scan,row)
    report=final["original_report"][0]
    for role in ("training_reference","historical_simulation"):
        assert report["resources"][role]["method"]=="historical_catalogue"
    assert report["formal_acceptance"]["score"]["pairs"]==9
    with xr.open_dataset(BytesIO(final["files"][0][1])) as readback:
        assert np.isfinite(readback[VAR]).all()
        assert readback[VAR+"__recovered"].values[:,0,0].nonzero()[0].tolist()==[3,35]
        np.testing.assert_array_equal(readback.time_bounds.values,app.time_bounds.values)
