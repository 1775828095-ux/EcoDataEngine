"""Exact Batch 12 units, two independently surveyed locations and duplicate stops."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.prior_graph_replay import validate_replay_binding
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop import field_workflows
from ecodata.desktop.pair_processing import artifact
from test_batch006_bilinear_quantile_replay import fixture as thermal_fixture, VAR as TEMPERATURE
from test_batch006_bilinear_quantile_replay import ctx as thermal_context
from test_batch009_station_affine_history import VAR,REG,SIM,EARLY,LATER
from test_batch010_station_ratio_and_daily_scaling import configure_desktop,daily_scaling_context
from test_batch011_unit_affine_daily_dqm import dqm_fixture,fit_graph,repaired
from test_workflow_station_series import dataset

UNITS="units.harmonize"
MONTHLY="bias.prior_series_monthly_ratio"
RATIO="bias.prior_series_ratio"
SCALING="bias.xsdba_scaling"
POINTS="bridge.grid_to_points"
LAT_P=np.array([30.23,30.71])
LON_P=np.array([110.34,110.83])
SITE_IDS=np.array(["survey-17","survey-28"])

def units_fixture():
    app,hist,gauge,held=dqm_fixture()
    for dataset in (app,hist):
        numeric=repaired(dataset)
        dataset[VAR].values[:]=numeric.values/1000.
        dataset[VAR].attrs["units"]="m/day"
    return app,hist,gauge,held

def expected_ratio(app,hist,gauge,b):
    x=hist[VAR].values[:,0,0]*1000
    y=gauge[VAR].values[:,0,0]
    sim=app[VAR].values[:,0,0]*1000
    if b==MONTHLY:
        per_month=hist.time.dt.month.values
        slopes={i:y[per_month==i].sum()/x[per_month==i].sum() for i in range(1,13)}
        ratios=np.array([slopes[i] for i in app.time.dt.month.values])
    else:
        ratios=np.full(len(sim),y.sum()/x.sum())
    return sim*ratios,ratios

@pytest.mark.parametrize("ordinal,b",[(9,MONTHLY),(94,RATIO)])
def test_stable_units_historical_station_ratio_auto_scanner(ordinal,b,tmp_path):
    app,hist,gauge,held=units_fixture()
    g=fit_graph(UNITS,b,a_options={"target_unit":"mm/day"})
    pipe=UnifiedAlgorithmPipeline(REG)
    stable=pipe.run_graph(daily_scaling_context(app,hist,gauge),g,auto_bridge=False)
    expected,mult=expected_ratio(app,hist,gauge,b)
    ds=stable.data.dataset
    np.testing.assert_allclose(ds[VAR].values[:,0,0],expected,rtol=0,atol=1e-10)
    assert ds[VAR].attrs["units"]=="mm/day" and np.isfinite(ds[VAR]).all()
    receipt=stable.report["resource_preparation"]["prior_graph_replay"]
    assert receipt["operations"]==[UNITS] and receipt["training_records"]==730
    assert not receipt["used_application_values_for_fitting"]
    if b==MONTHLY: assert len(np.unique(mult))==2
    alt=app.copy(deep=True);alt[VAR].values[7,0,0]+=.001
    updated=pipe.run_graph(daily_scaling_context(alt,hist,gauge),g,auto_bridge=False).data.dataset
    delta=(updated[VAR]-ds[VAR]).values[:,0,0]
    assert np.flatnonzero(abs(delta)>1e-10).tolist()==[7]
    assert delta[7]==pytest.approx(mult[7])
    other=gauge.copy(deep=True);other[VAR].values*=1.03
    independent=pipe.run_graph(daily_scaling_context(app,hist,other),g,auto_bridge=False).data.dataset
    np.testing.assert_allclose(independent[VAR].values,ds[VAR].values*1.03,rtol=0,atol=1e-10)
    scan,row=configure_desktop(tmp_path,dict(app=app,hist=hist,gauge=gauge,held=held),
               fit_graph(UNITS,b,replay=False,a_options={"target_unit":"mm/day"}),reference=True)
    field_workflows.verify(scan,[row]);assert row["field_trial_passed"],row["field_trials"]
    lock=scan["_workflow_sample_locks"][(row["task"],VAR)]
    assert len(lock.days)==9 and all(set(lock.days).isdisjoint(dates) for dates in scan["_workflow_development_days"].values())
    final=field_workflows.selected_result(scan,row)
    assert final["original_report"][0]["formal_acceptance"]["score"]["pairs"]==9
    with xr.open_dataset(BytesIO(final["files"][0][1])) as yes:
        np.testing.assert_allclose(yes[VAR].values[:,0,0],expected,rtol=0,atol=1e-10)
        np.testing.assert_array_equal(yes.time_bounds.values,app.time_bounds.values)

def test_monthly_still_requires_actual_samples_from_all_twelve_months():
    app,hist,gauge,_=units_fixture()
    hist=hist.isel(time=slice(0,185));gauge=gauge.isel(time=slice(0,185))
    with pytest.raises(ValueError,match="every calendar month"):
        UnifiedAlgorithmPipeline(REG).run_graph(daily_scaling_context(app,hist,gauge),
                    fit_graph(UNITS,MONTHLY,a_options={"target_unit":"mm/day"}),auto_bridge=False)

def point_fixture():
    app,hist,_,_=thermal_fixture()
    for model in (app,hist): model.attrs["source_role"]="forecast"
    ge=xr.Dataset(coords=dict(point=np.arange(2),lat=("point",LAT_P),lon=("point",LON_P),
                             station_id=("point",SITE_IDS)),
                  attrs=dict(crs="EPSG:4326",source_id="surveyed-point-positions-17-28",
                             source_role="surveyed_geometry"))
    t=np.arange(hist.sizes["time"],dtype=float)
    series=283.7+1.1*np.sin(t*.33)+.35*np.cos(t*.17)+.016*t
    values=series[:,None]+np.array([.19,.7])[None,:]
    independent=xr.Dataset({TEMPERATURE:(("time","point"),values,dict(hist[TEMPERATURE].attrs,
            spatial_semantics="point",split="train",source_role="measured"))},
            coords={**dict(ge.coords),"time":hist.time},
            attrs=dict(crs="EPSG:4326",source_id="independent-early-measured-17-28",source_role="measured",
                split="train",ecodata_resource_role="training_reference",ecodata_resource_provenance="measured",ecodata_resource_for=app.attrs["source_id"],
                ecodata_resource_variable=TEMPERATURE))
    independent["time_bounds"]=hist.time_bounds
    return app,hist,ge,independent

def calibrate_ctx(ds,geo,**kwargs):
    return replace(thermal_context(ds,**kwargs),sources=(EcoDataBundle(ds),EcoDataBundle(geo)))

def point_g(scaling=True,replay=False):
    first=dict(id="sample",algorithm=POINTS,parents=["source:0","source:1"],parameters=dict(method="linear"))
    if not scaling:return dict(nodes=[first],output="sample")
    b=dict(id="adjust",algorithm=SCALING,parents=["sample"],parameters=dict(adjustment_kind="+",
                  **({"replay_training_prefix":True} if replay else {})))
    return dict(nodes=[first,b],output="adjust")

def sample_answer(ds):
    return ds[TEMPERATURE].interp(lat=xr.DataArray(LAT_P,dims="point"),
       lon=xr.DataArray(LON_P,dims="point"),method="linear").values

def exact_checked_point_history(a,hist,ge,reference):
    deadline=pd.Timestamp(a.time.values[0])
    validate_replay_binding("historical_simulation",hist,a,TEMPERATURE,deadline)
    validate_replay_binding("training_reference",reference,a,TEMPERATURE,deadline)
    assert ge.attrs["source_role"]=="surveyed_geometry" and not ge.data_vars and "time" not in ge.coords
    pipe=UnifiedAlgorithmPipeline(REG)
    earlier=pipe.run_graph(calibrate_ctx(hist,ge),point_g(False),auto_bridge=False).data.dataset
    for axis in ("lat","lon"):
        np.testing.assert_array_equal(ge[axis].values,reference[axis].values)
        np.testing.assert_array_equal(earlier[axis].values,ge[axis].values)
    np.testing.assert_array_equal(ge.station_id,reference.station_id)
    np.testing.assert_array_equal(earlier.time_bounds.values,reference.time_bounds.values)
    np.testing.assert_allclose(earlier[TEMPERATURE].values,sample_answer(hist),rtol=0,atol=1e-10)
    return earlier

def test_24_actual_two_parent_sample_then_scaling_with_checked_independent_earlier_points():
    a,hist,geo,reference=point_fixture()
    early=exact_checked_point_history(a,hist,geo,reference)
    params=dict(historical_simulation=early[TEMPERATURE].assign_attrs(split="train"),
                training_reference=reference[TEMPERATURE],calibration_source_id=a.attrs["source_id"])
    pipe=UnifiedAlgorithmPipeline(REG)
    result=pipe.run_graph(calibrate_ctx(a,geo,**params),point_g(),auto_bridge=False,allow_method_replanning=False)
    ds=result.data.dataset
    assert [n["algorithm"] for n in result.report["graph"]["nodes"]]==[POINTS,SCALING]
    assert ds[TEMPERATURE].shape==(42,2) and np.isfinite(ds[TEMPERATURE]).all()
    expected=sample_answer(a)+(reference[TEMPERATURE].values-sample_answer(hist)).mean(axis=0)
    np.testing.assert_allclose(ds[TEMPERATURE].values,expected,rtol=0,atol=1e-10)
    assert ds.attrs["source_role"]=="forecast"
    delta_raw=a.copy(deep=True);delta_raw[TEMPERATURE].values[7,1,1]+=2.5
    perturbed=pipe.run_graph(calibrate_ctx(delta_raw,geo,**params),point_g(),auto_bridge=False).data.dataset
    diff=(perturbed[TEMPERATURE]-ds[TEMPERATURE]).values
    expected_diff=sample_answer(delta_raw)-sample_answer(a)
    assert np.count_nonzero(abs(diff)>1e-10)==1 and diff[7,0]>.15
    np.testing.assert_allclose(diff,expected_diff,rtol=0,atol=1e-10)
    dst,_=artifact(ds,"batch012-proven-grid-points-scaling.nc",TEMPERATURE)
    with xr.open_dataset(BytesIO(dst[1])) as check:
        np.testing.assert_allclose(check[TEMPERATURE].values,expected,rtol=0,atol=1e-10)
        np.testing.assert_array_equal(check.time_bounds.values,a.time_bounds.values)
        np.testing.assert_array_equal(check.lat.values,LAT_P)
        np.testing.assert_array_equal(check.lon.values,LON_P)
    verified=pipe.run_graph(calibrate_ctx(a,geo,prior_resources=dict(historical_simulation=hist,training_reference=reference)),
                            point_g(replay=True),auto_bridge=False)
    np.testing.assert_allclose(verified.data.dataset[TEMPERATURE].values,expected,rtol=0,atol=1e-10)
    assert verified.data.dataset[TEMPERATURE].attrs["source_role"]=="model_estimate"
    receipt=verified.report["resource_preparation"]["prior_graph_replay"]
    assert receipt["operations"]==[POINTS]
    assert receipt["verified_survey_geometry"]["site_ids"]==SITE_IDS.tolist()
    assert not receipt["verified_survey_geometry"]["geometry_used_measurements"]
    how=dict(historical_simulation=hist,training_reference=reference)
    changed=pipe.run_graph(calibrate_ctx(delta_raw,geo,prior_resources=how),
                           point_g(replay=True),auto_bridge=False).data.dataset
    np.testing.assert_allclose((changed[TEMPERATURE]-verified.data.dataset[TEMPERATURE]).values,
                                expected_diff,rtol=0,atol=1e-10)
    added=reference.copy(deep=True);added[TEMPERATURE].values[:,0]+=.4
    measured_change=pipe.run_graph(calibrate_ctx(a,geo,prior_resources={**how,"training_reference":added}),
                                   point_g(replay=True),auto_bridge=False).data.dataset
    np.testing.assert_allclose((measured_change[TEMPERATURE]-verified.data.dataset[TEMPERATURE]).values,
                                np.tile([.4,0.],(42,1)),rtol=0,atol=1e-10)

def test_24_refuses_same_point_indices_when_early_survey_support_is_shifted():
    a,hist,geo,reference=point_fixture()
    wrong=reference.assign_coords(lon=reference.lon+.02)
    p=dict(prior_resources=dict(historical_simulation=hist,training_reference=wrong))
    with pytest.raises(ValueError,match="point coordinates|point locations"):
        UnifiedAlgorithmPipeline(REG).run_graph(calibrate_ctx(a,geo,**p),point_g(replay=True),auto_bridge=False)


def test_24_actual_scanner_links_checked_static_survey_only_and_locks_points(tmp_path):
    from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources
    app,hist,points,gauge=point_fixture()
    locator=points.drop_vars("station_id").assign(surveyed_location_id=("point",SITE_IDS))
    later=gauge.isel(time=slice(0,app.sizes["time"])).copy(deep=True).assign_coords(time=app.time)
    later["time_bounds"]=app.time_bounds
    later.attrs=dict(crs="EPSG:4326",source_id="independent-locked-survey-17-28",source_role="independent_validation",split="holdout")
    later[TEMPERATURE].attrs=dict(later[TEMPERATURE].attrs,split="holdout",source_role="independent_validation")
    j=np.arange(app.sizes["time"],dtype=float)
    later[TEMPERATURE].values[:]=(283.9+1.12*np.sin(j*.34+.11)+.38*np.cos(j*.16)+.018*j)[:,None]+np.array([.26,.79])
    for name,ds in dict(app=app,hist=hist,gauge=gauge,geometry=locator,held=later).items():
        ds.to_netcdf(tmp_path/(name+".nc"))
    scan,_=Scanner().scan(tmp_path)
    ids,approved={},{}
    for i,row in enumerate(scan["rows"],1):
        name="surveyed_location_id" if row["name"]=="geometry.nc" else TEMPERATURE
        j,field=next((j,field) for j,field in enumerate(row["fields"],1) if field["name"]==name)
        ident=f"D{i}.F{j}"; ids[row["name"]]=ident
        approved[ident]=dict(variable_name=name,header=field.get("original_header",name))
    proto=make_field_workflow_protocol(scan,{"fields":[ids[k] for k in ("app.nc","geometry.nc","held.nc")]},
                                      {"target_unit":"K"},approved)
    include_training_resources(scan,proto,approved)
    requested=point_g()
    requested["nodes"][0]["parents"]=[ids["app.nc"],ids["geometry.nc"]]
    row=field_workflow_option(dict(graph=requested),dict(id="batch012-same-survey-point-scaling",field_workflow_protocol=proto))
    assert row["automatic_connections"][-1]["fields"]==dict(historical_simulation=ids["hist.nc"],
                                                               training_reference=ids["gauge.nc"])
    field_workflows.verify(scan,[row]);assert row["field_trial_passed"],row["field_trials"]
    lock=scan["_workflow_sample_locks"][(row["task"],TEMPERATURE)]
    assert len(lock.days)==9 and all(set(lock.days).isdisjoint(dates) for dates in scan["_workflow_development_days"].values())
    final=field_workflows.selected_result(scan,row)
    report=final["original_report"][0]
    assert report["formal_acceptance"]["score"]["pairs"]==18
    assert report["resources"]["prior_graph_replay"]["verified_survey_geometry"]["site_ids"]==SITE_IDS.tolist()
    want=sample_answer(app)+(gauge[TEMPERATURE].values-sample_answer(hist)).mean(axis=0)
    with xr.open_dataset(BytesIO(final["files"][0][1])) as reopened:
        np.testing.assert_allclose(reopened[TEMPERATURE].values,want,rtol=0,atol=1e-10)
        np.testing.assert_array_equal(reopened.station_id.values,SITE_IDS)
        np.testing.assert_array_equal(reopened.time_bounds.values,app.time_bounds.values)


@pytest.mark.parametrize("ordinal,first",[(34,"bias.xsdba_eqm"),(69,"bias.xsdba_dqm")])
def test_duplicate_adjustment_is_refused_after_true_same_precipitation_A_then_ratio(ordinal,first):
    app,hist,gauge,_=dqm_fixture()
    app=app.assign({VAR:repaired(app)})
    early=repaired(hist)
    cfg=dict(training_reference=gauge[VAR].assign_attrs(split="train"),historical_simulation=early.assign_attrs(split="train"))
    fitted=xr.Dataset({"mean_ratio":xr.DataArray(float(gauge[VAR].sum()/early.sum()))},
                      attrs=dict(calibration_source_id=SIM,training_end=str(hist.time.values[-1])))
    pipe=UnifiedAlgorithmPipeline(REG)
    ctx=replace(daily_scaling_context(app,hist,gauge),parameters=dict(**cfg,fitted_state=fitted))
    ag=dict(id="first",algorithm=first,parents=["source:0"],parameters=dict(nquantiles=10,adjustment_kind="+"))
    one=pipe.run_graph(ctx,dict(nodes=[ag],output="first"),auto_bridge=False).data.dataset
    assert one.attrs["bias_adjustment_applied"]==first and np.isfinite(one[VAR]).all()
    assert float(abs(one[VAR]-app[VAR]).max())>.2
    bg=dict(id="last",algorithm=RATIO,parents=["source:0"],parameters={})
    two=pipe.run_graph(ctx,dict(nodes=[bg],output="last"),auto_bridge=False).data.dataset
    assert two.attrs["calibration_signature"]=="prior_series_ratio" and float(abs(two[VAR]-app[VAR]).max())>.2
    with pytest.raises(ValueError,match="second bias correction"):
        pipe.run_graph(ctx,dict(nodes=[ag,{**bg,"parents":["first"]}],output="last"),auto_bridge=False)


@pytest.mark.parametrize("bad,reason",[
   ("wrong_ids","station IDs differ"),("timed_geometry","immutable surveyed"),
   ("protected_marker","immutable surveyed"),("forecast_as_geometry","immutable surveyed"),
   ("wrong_period","before the original"),("extra_geometry_values","immutable surveyed"),
   ("coordinate_override","may not override"),
])
def test_point_scaling_replay_refuses_unverified_or_protected_geometry_and_history(bad,reason):
    a,hist,geo,reference=point_fixture()
    if bad=="wrong_ids":
        reference=reference.assign_coords(station_id=("point",SITE_IDS[::-1]))
    if bad=="timed_geometry":
        geo=geo.assign_coords(time=np.datetime64("2020-01-01"))
    if bad=="protected_marker":
        geo.station_id.attrs["split"]="holdout"
    if bad=="forecast_as_geometry":
        geo.attrs["source_role"]="forecast"
    if bad=="wrong_period":
        reference=reference.assign_coords(time=a.time.values[0]+np.arange(reference.sizes["time"])*np.timedelta64(1,"D"))
    if bad=="extra_geometry_values":
        geo["measured_temperature"]=("point",[287.,289.])
    p=dict(prior_resources=dict(historical_simulation=hist,training_reference=reference))
    if bad=="coordinate_override": p.update(points_lat=LAT_P.tolist(),points_lon=LON_P.tolist())
    with pytest.raises(ValueError,match=reason):
        UnifiedAlgorithmPipeline(REG).run_graph(calibrate_ctx(a,geo,**p),point_g(replay=True),auto_bridge=False)
