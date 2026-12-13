"""Batch10: same-source station ratio, daily recovery + Scaling, and double bias."""
from io import BytesIO
import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.desktop import field_workflows
from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from ecodata.desktop.workflow_alternatives import include_training_resources
from test_batch009_station_affine_history import (
    VAR, SIM, GEO, EARLY, LATER, ENTITY, REG, BRIDGE, runtime, assembled, expected_parent, fixture,
)
from test_batch009_station_affine_history import test_real_first_correction_cannot_feed_monthly_correction_again as check_double
from test_workflow_station_series import algorithm_context, dataset, graph

NEAREST="spatial.nearest"
RATIO="bias.prior_series_ratio"
RECOVERY="reconstruction.daily_nearest"
SCALING="bias.xsdba_scaling"

def ratio_graph(*,replay=True,with_bridge=True, spatial=NEAREST):
    g=assembled(spatial,replay=replay,with_bridge=with_bridge)
    g["nodes"][-1]["algorithm"]=RATIO
    return g

def exact_ratio(app,hist,gauge,**options):
    return UnifiedAlgorithmPipeline(REG).run_graph(runtime(app,gauge,hist,**options),ratio_graph(),
                                                     auto_bridge=False,allow_method_replanning=False)

def control_ratio(app,hist,gauge):
    power=float(gauge[VAR].sum())/float(np.sum(expected_parent(hist,NEAREST)))
    return power*expected_parent(app,NEAREST),power

def configure_desktop(folder, datasets, workflow, *, geometry=False, reference=False):
    if geometry:
        datasets={**datasets,"geometry":GEO.assign(target_mesh=(("lat","lon"),np.ones((3,3)),dict(units="1")))}
    for name,ds in datasets.items():
        ds.to_netcdf(folder/(name+".nc"))
    scan,_=Scanner().scan(folder)
    ids,checked={},{}
    for i,r in enumerate(scan["rows"],1):
        needed="target_mesh" if r["name"]=="geometry.nc" else VAR
        j,f=next((j,f) for j,f in enumerate(r["fields"],1) if f["name"]==needed)
        fid=f"D{i}.F{j}";ids[r["name"]]=fid
        checked[fid]=dict(variable_name=needed,header=f.get("original_header",needed))
    task_keys=["app.nc"]+(["geometry.nc"] if geometry else [])+(["held.nc"] if reference else [])
    proto=make_field_workflow_protocol(scan,{"fields":[ids[key] for key in task_keys]},
                                     {"target_unit":"mm/day"},checked)
    include_training_resources(scan,proto,checked)
    workflow["nodes"][0]["parents"]=[ids["app.nc"]]
    row=field_workflow_option(dict(graph=workflow,resource_bindings={"target_grid":ids["geometry.nc"]} if geometry else {}),
                              dict(id="batch010-exact-history",field_workflow_protocol=proto))
    assert row["automatic_connections"][-1]["fields"]==dict(historical_simulation=ids["hist.nc"],
                                                               training_reference=ids["gauge.nc"])
    return scan,row

def test_14_nearest_bridge_ratio_uses_actual_replayed_target_and_both_inputs(tmp_path):
    app,hist,gauge,_=fixture()
    result=exact_ratio(app,hist,gauge)
    assert [x["algorithm"] for x in result.report["graph"]["nodes"]]==[NEAREST,BRIDGE,RATIO]
    ds=result.data.dataset
    expected,ratio=control_ratio(app,hist,gauge)
    assert ratio>1 and ds.attrs["source_id"]==SIM and ds.attrs["entity_id"]==ENTITY
    assert ds[VAR].attrs["spatial_semantics"]=="point_estimate" and ds[VAR].attrs["source_role"]=="model_estimate"
    np.testing.assert_allclose(ds[VAR].values[:,0,0],expected,rtol=0,atol=1e-10)
    proof=result.report["resource_preparation"]["prior_graph_replay"]
    assert proof["operations"]==[NEAREST,BRIDGE] and proof["training_records"]==70
    assert proof["station_point_pair"]["independent_measured_source"]==gauge.attrs["source_id"]
    assert not proof["used_application_values_for_fitting"]
    raw=app.copy(deep=True)
    raw[VAR].values[7,3,3]+=2.5
    perturbed=exact_ratio(raw,hist,gauge).data.dataset
    difference=(perturbed[VAR]-ds[VAR]).values[:,0,0]
    assert np.count_nonzero(abs(difference)>1e-10)==1
    assert difference[7]==pytest.approx(2.5*ratio)
    earlier=gauge.copy(deep=True)
    earlier[VAR].values*=1.05
    np.testing.assert_allclose(exact_ratio(app,hist,earlier).data.dataset[VAR],ds[VAR]*1.05,rtol=0,atol=1e-10)
    direct=hist[VAR].sel(lat=30.4,lon=110.4,method="nearest").values
    assert np.max(abs(expected-expected_parent(app,NEAREST)*(float(gauge[VAR].sum())/direct.sum())))>.09
    scan,row=configure_desktop(tmp_path,dict(app=app,hist=hist,gauge=gauge),ratio_graph(replay=False,with_bridge=False),
                               geometry=True)
    assert [x["algorithm"] for x in row["graph"]["nodes"]]==[NEAREST,BRIDGE,RATIO]
    field_workflows.verify(scan,[row])
    assert row["field_trial_passed"],row["field_trials"]
    lock=scan["_workflow_sample_locks"][(row["task"],VAR)]
    assert len(lock.days)==9 and set(lock.days).isdisjoint(*scan["_workflow_development_days"].values())
    final=field_workflows.selected_result(scan,row)
    with xr.open_dataset(BytesIO(final["files"][0][1])) as out:
        np.testing.assert_allclose(out[VAR].values[:,0,0],expected,rtol=0,atol=1e-10)
        np.testing.assert_array_equal(out.time_bounds.values,app.time_bounds.values)
    assert final["original_report"][0]["formal_acceptance"]["score"]["status"]=="not_scored"

@pytest.mark.parametrize("bad,reason",[
    ("wrong_unit","(?i)units"),("no_rain_observed","positive"),
    ("same_source","independent source"),("stale","pre-fitted state"),
    ("prior_no_rain","positive"),("unreviewed_spatial_statistic","restricted|limited"),
    ("actual_parent_no_proof","same-prefix receipt"),
])
def test_14_rejects_unverified_or_zero_information_ratio(bad,reason):
    app,hist,gauge,_=fixture()
    if bad=="actual_parent_no_proof":
        with pytest.raises(ValueError,match=reason):
            UnifiedAlgorithmPipeline(REG).run_graph(runtime(app,gauge,hist),ratio_graph(replay=False),auto_bridge=False)
        return
    if bad=="unreviewed_spatial_statistic":
        # Exact modern bilinear now has its own positive, causal history test;
        # an unrelated interpolation prefix remains unsupported for this ratio.
        with pytest.raises(ValueError,match=reason):
            UnifiedAlgorithmPipeline(REG).run_graph(runtime(app,gauge,hist),ratio_graph(spatial="spatial.xarray_max"),
                                                    auto_bridge=False)
        return
    if bad=="wrong_unit": gauge[VAR].attrs["units"]="degC"
    if bad=="no_rain_observed": gauge[VAR].values[:]=0.
    if bad=="same_source": gauge.attrs["source_id"]=SIM
    if bad=="prior_no_rain": hist[VAR].values[:]=0.
    extras={}
    if bad=="stale":
        extras["fitted_state"]=xr.Dataset({"mean_ratio":xr.DataArray(1.5)},attrs=dict(
             calibration_source_id=SIM,training_end="2024-01-01",unit="mm/day",retained_entity_id=ENTITY))
    with pytest.raises(ValueError,match=reason):
        exact_ratio(app,hist,gauge,**extras)

def station_fixture():
    app=dataset("D",42,daily=True,station=True,earliest=LATER,missing=(3,35))
    hist=dataset("D",70,daily=True,station=True,earliest=EARLY,split="train",missing=(8,20))
    gauge=dataset("D",70,daily=True,station=True,measured=True,earliest=EARLY,split="train")
    held=dataset("D",42,daily=True,station=True,measured=True,earliest=LATER,split="holdout")
    for ds,role in ((hist,"historical_simulation"),(gauge,"training_reference")):
        ds.attrs.update(ecodata_resource_role=role,ecodata_resource_for=SIM,ecodata_resource_variable=VAR)
    gauge.attrs["ecodata_resource_provenance"]="measured"
    gauge[VAR].values[:,0,0]=1.2+1.035*(26.+.13*np.arange(70))+.15*np.sin(.28*np.arange(70))
    held[VAR].values[:,0,0]=1.25+1.04*(26.+.13*np.arange(42))+.2*np.sin(.34*np.arange(42))
    held.attrs.update(source_id="independent-unseen-later-same-rain-gauge",source_role="independent_validation")
    for ds in (app,hist,gauge,held):
        ds[VAR].attrs["physical_definition"]="same UTC 24-hour accumulated precipitation"
        ds.time.encoding["units"]=ds.time_bounds.encoding["units"]="days since 2000-01-01"
    return app,hist,gauge,held

def daily_scaling_graph(replay=True):
    g=graph(RECOVERY,SCALING)
    g["nodes"][-1]["parameters"]=dict(adjustment_kind="+",**({"replay_training_prefix":True} if replay else {}))
    return g

def daily_scaling_context(app,hist,gauge):
    return algorithm_context(app,with_target=False,
                             prior_resources=dict(historical_simulation=hist,training_reference=gauge))

def expected_recovery(ds):
    values=np.array(ds[VAR].values[:,0,0])
    valid=np.flatnonzero(np.isfinite(values))
    for i in np.flatnonzero(~np.isfinite(values)):
        values[i]=values[valid[np.argmin(abs(valid-i))]]
    return values

def expected_scaling(app,hist,gauge):
    return expected_recovery(app)+(gauge[VAR].values[:,0,0]-expected_recovery(hist)).mean()

def test_29_stable_daily_recovery_scaling_replays_actual_earlier_station_and_scored_lock(tmp_path):
    app,hist,gauge,held=station_fixture()
    pipe=UnifiedAlgorithmPipeline(REG)
    ctx=daily_scaling_context(app,hist,gauge)
    whole=pipe.run_graph(ctx,daily_scaling_graph(),auto_bridge=False,allow_method_replanning=False)
    out=whole.data.dataset
    expected=expected_scaling(app,hist,gauge)
    np.testing.assert_allclose(out[VAR].values[:,0,0],expected,rtol=0,atol=1e-10)
    proof=whole.report["resource_preparation"]["prior_graph_replay"]
    assert proof["operations"]==[RECOVERY] and proof["training_records"]==70
    assert whole.report["trace"][-2]["outputs"]["field"]["metadata"]["report"]["filled"]==2
    assert out[VAR+"__recovered"].values[:,0,0].nonzero()[0].tolist()==[3,35]
    raw=app.copy(deep=True)
    # Alter only the original neighbour supplying the recovered day 3. The
    # resulting day 3 affects B only if it truly uses A's recovered value.
    raw[VAR].values[2,0,0]+=.8
    altered=pipe.run_graph(daily_scaling_context(raw,hist,gauge),daily_scaling_graph(),auto_bridge=False).data.dataset
    diff=(altered[VAR]-out[VAR]).values[:,0,0]
    assert np.flatnonzero(abs(diff)>1e-10).tolist()==[2,3]
    np.testing.assert_allclose(diff[[2,3]],.8,rtol=0,atol=1e-10)
    wrong=gauge.assign_coords(lon=gauge.lon+.01)
    with pytest.raises(ValueError,match="spatial support coordinates differ"):
        pipe.run_graph(daily_scaling_context(app,hist,wrong),daily_scaling_graph(),auto_bridge=False)
    scan,row=configure_desktop(tmp_path,dict(app=app,hist=hist,gauge=gauge,held=held),daily_scaling_graph(replay=False),
                               reference=True)
    field_workflows.verify(scan,[row])
    assert row["field_trial_passed"],row["field_trials"]
    lock=scan["_workflow_sample_locks"][(row["task"],VAR)]
    assert len(lock.days)==9 and set(lock.days).isdisjoint(*scan["_workflow_development_days"].values())
    final=field_workflows.selected_result(scan,row)
    with xr.open_dataset(BytesIO(final["files"][0][1])) as current:
        np.testing.assert_allclose(current[VAR].values[:,0,0],expected,rtol=0,atol=1e-10)
        np.testing.assert_array_equal(current.time_bounds.values,app.time_bounds.values)
    score=final["original_report"][0]["formal_acceptance"]["score"]
    assert score["status"]=="scored" and score["pairs"]==9

def test_74_true_qdm_is_not_monthly_calibrated_again():
    check_double(74,"bias.xsdba_qdm")
