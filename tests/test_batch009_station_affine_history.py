"""Batch 9: exact first algorithm, unique gauge, independent prior and numerical output."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.station_series import station_target_from_dataset
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from ecodata.algorithms.platform_search import platform_registry
from test_workflow_station_series import VAR, dataset, algorithm_context, graph, ENTITY

A=[(81,"spatial.regrid.bilinear"),(51,"spatial.nearest")]
B="bias.prior_series_affine"
MONTHLY="bias.prior_series_monthly_ratio"
BRIDGE="bridge.station_series"
SIM="model_input"
REG=platform_registry()
LAT,LON=(30.11,30.62,30.91),(110.11,110.62,110.91)
GEO=xr.Dataset(coords=dict(lat=list(LAT),lon=list(LON)),attrs=dict(crs="EPSG:4326"))
EARLY="2023-01-01"
LATER="2025-03-01"

def fixture():
    app=dataset("D",42,daily=True,earliest=LATER)
    hist=dataset("D",70,daily=True,earliest=EARLY,split="train")
    gauge=dataset("D",70,daily=True,station=True,measured=True,earliest=EARLY,split="train")
    held=dataset("D",42,daily=True,station=True,measured=True,earliest=LATER,split="holdout")
    for model in (app,hist):
        i=np.arange(model.sizes['time'])
        # Time-varying spatial gradient: bypassing the real A on early data
        # cannot accidentally cancel a spatially constant additive difference.
        model[VAR].values += (.08*np.sin(i*.4))[:,None,None] * (
            (model.lat.values-30.)[None,:,None] + (model.lon.values-110.)[None,None,:])
    i=np.arange(70,dtype=float)
    gauge[VAR].values[:,0,0]=1.4+1.04*(26.+.13*i)+.17*np.sin(i*.32+.1)
    j=np.arange(42,dtype=float)
    held[VAR].values[:,0,0]=1.5+1.04*(26.+.14*j)+.36*np.sin(j*.35+.2)
    held.attrs.update(source_id="locked-same-physical-gauge-app-period",source_role="independent_validation")
    gauge.attrs["ecodata_resource_provenance"]="measured"
    for ds,role in ((hist,"historical_simulation"),(gauge,"training_reference")):
        ds.attrs.update(ecodata_resource_role=role,ecodata_resource_for=SIM,ecodata_resource_variable=VAR)
    for ds in (app,hist,gauge,held):
        ds[VAR].attrs.update(physical_definition="same UTC 24-hour accumulated precipitation")
        ds.time.encoding["units"]=ds.time_bounds.encoding["units"]="days since 2000-01-01"
    return app,hist,gauge,held

def expected_parent(ds,a):
    k="linear" if a=="spatial.regrid.bilinear" else "nearest"
    p=ds[VAR].interp(lat=LAT[1],lon=LON[1],method=k)
    return np.asarray(p.values)

def assembled(a,*,replay=True,with_bridge=True):
    g=graph(a,B,station_series="daily_precipitation" if with_bridge else None)
    g["nodes"][-1]["parameters"]={"replay_training_prefix":True} if replay else {}
    return g

def runtime(ds,gauge,hist=None,**more):
    raw=algorithm_context(ds,with_target=False)
    parameters={"target_grid":GEO,"verified_station_target":station_target_from_dataset(gauge,VAR),**more}
    if hist is not None:
        parameters["prior_resources"]=dict(historical_simulation=hist,training_reference=gauge)
    return replace(raw,target_lat=LAT,target_lon=LON,parameters=parameters)

def whole(ds,a,gauge,history=None,**more):
    return UnifiedAlgorithmPipeline(REG).run_graph(runtime(ds,gauge,history,**more),assembled(a),
                                                    auto_bridge=False,allow_method_replanning=False)

def scale_oracle(app,hist,gauge,a):
    calibration=np.polyfit(expected_parent(hist,a),gauge[VAR].values[:,0,0],1)
    return np.polyval(calibration,expected_parent(app,a)),calibration

@pytest.mark.parametrize("ordinal,a",A)
def test_exact_same_prefix_affine_fit_and_readback(ordinal,a):
    app,hist,gauge,_=fixture()
    result=whole(app,a,gauge,hist)
    assert [x["algorithm"] for x in result.report["graph"]["nodes"]]==[a,BRIDGE,B]
    ds=result.data.dataset
    names,coefs=scale_oracle(app,hist,gauge,a)
    np.testing.assert_allclose(ds[VAR].values[:,0,0],names,rtol=0,atol=1e-10)
    assert ds[VAR].shape==(42,1,1) and np.isfinite(ds[VAR]).all()
    assert ds[VAR].attrs["source_role"]=="model_estimate"
    assert ds[VAR].attrs["spatial_semantics"]=="point_estimate"
    assert ds.attrs["entity_id"]==ENTITY and ds.attrs["source_id"]==SIM
    proof=result.report["resource_preparation"]["prior_graph_replay"]
    assert proof["operations"]==[a,BRIDGE] and proof["training_records"]==70
    assert not proof["used_application_values_for_fitting"]
    assert proof["station_point_pair"]["independent_measured_source"]==gauge.attrs["source_id"]
    assert proof["station_point_pair"]["selected_parent_grid_coordinate"]==[LAT[1],LON[1]]
    assert np.max(abs(expected_parent(app,a)-app[VAR].sel(lat=30.4,lon=110.4,method="nearest").values))>.04
    direct_history=hist[VAR].sel(lat=30.4,lon=110.4,method="nearest").values
    wrong_fit=np.polyfit(direct_history,gauge[VAR].values[:,0,0],1)
    assert np.max(abs(names-np.polyval(wrong_fit,expected_parent(app,a))))>.04
    other_gauge=gauge.copy(deep=True)
    other_gauge[VAR].values += .4
    changed_gauge=whole(app,a,other_gauge,hist).data.dataset
    np.testing.assert_allclose((changed_gauge[VAR]-ds[VAR]).values,.4,rtol=0,atol=1e-10)
    raw=app.copy(deep=True)
    # Nearest uses original lat .6/lon .6; bilinear legitimately gives it a fractional weight.
    raw[VAR].values[7,3,3]+=2.5
    changed=whole(raw,a,gauge,hist).data.dataset
    diff=(changed[VAR]-ds[VAR]).values[:,0,0]
    expected=coefs[0]*(expected_parent(raw,a)-expected_parent(app,a))
    np.testing.assert_allclose(diff,expected,rtol=0,atol=1e-10)
    assert np.count_nonzero(np.abs(diff)>1e-9)==1 and diff[7]>1.
    file,_=artifact(ds,"batch009-real-precip-affine.nc",VAR)
    with xr.open_dataset(BytesIO(file[1])) as out:
        xr.testing.assert_allclose(out[VAR],ds[VAR])
        np.testing.assert_array_equal(out.time_bounds.values,app.time_bounds.values)

@pytest.mark.parametrize("failure,reason",[
    ("wrong_site","same station|station/entity"),("same_source","independent source"),
    ("shifted_bound","interval|midnight"),("late_history","before the original application"),
    ("prefit","pre-fitted state"),("missing_history","complete finite"),
    ("unverified_parent","same-prefix receipt"),
    ("negative_zero_boundary","zero boundary"),
])
def test_exact_affine_replay_blocks_bad_support(failure,reason):
    a=A[0][1]
    app,hist,gauge,_=fixture()
    params={}
    if failure=="wrong_site":
        gauge=gauge.assign_attrs(entity_id="other")
        params["verified_station_target"]=station_target_from_dataset(fixture()[2],VAR)
    if failure=="same_source":gauge=gauge.assign_attrs(source_id=SIM)
    if failure=="shifted_bound":gauge.time_bounds.values[:]+=np.timedelta64(1,"h")
    if failure=="late_history":
        hist=hist.assign_coords(time=hist.time+np.timedelta64(800,"D"))
        hist.time_bounds.values[:]+=np.timedelta64(800,"D")
    if failure=="prefit":
        params["fitted_state"]=xr.Dataset({"affine_slope":xr.DataArray(1.5),"affine_intercept":xr.DataArray(1.)},
            attrs=dict(calibration_source_id=SIM,training_end="2024-01-01",unit="mm/day",retained_entity_id=ENTITY))
    if failure=="missing_history":hist[VAR].values[10]=np.nan
    if failure=="negative_zero_boundary":gauge[VAR].values -= 4.
    if failure=="unverified_parent":
        pipe=UnifiedAlgorithmPipeline(REG)
        with pytest.raises(ValueError,match=reason):
            pipe.run_graph(runtime(app,gauge,**params),assembled(a,replay=False),auto_bridge=False,allow_method_replanning=False)
        return
    with pytest.raises(ValueError,match=reason):
        whole(app,a,gauge,hist,**params)

@pytest.mark.parametrize("ordinal,a",[(76,"bias.xsdba_scaling"),(96,"bias.dynamic_regime")])
def test_real_first_correction_cannot_feed_monthly_correction_again(ordinal,a):
    app,hist,locator,_=fixture()
    measured_grid = hist[VAR].copy(deep=True)
    measured_grid.values *= 1.14
    params=dict(historical_simulation=hist[VAR].assign_attrs(split="train"),
                training_reference=measured_grid.assign_attrs(split="train"),
                calibration_source_id=SIM,adjustment_kind="*")
    obs=None
    if ordinal==96:
        gen=np.random.default_rng(20261211)
        la=gen.uniform(float(app.lat.min())+.01,float(app.lat.max())-.01,42)
        lo=gen.uniform(float(app.lon.min())+.01,float(app.lon.max())-.01,42)
        obs=pd.DataFrame(dict(station_id=[f"s{i}" for i in range(42)],longitude=lo,latitude=la,
          value=31.0+.68*(la-30.)+.47*(lo-110.)+.07*np.sin(np.arange(42)),unit="mm/day",split="train",qc_flag="VALID"))
    # Completed stand-alone monthly state from genuine paired earlier all-month
    # synthetic precipitation, not copied from a previous trial or A's values.
    rain=dataset("D",365,daily=True,station=True,earliest=EARLY,split="train")
    gauge=dataset("D",365,daily=True,station=True,measured=True,earliest=EARLY,split="train")
    gauge[VAR].values[:,0,0] *= (1.12+.01*gauge.time.dt.month.values)
    ratio=gauge[VAR].groupby("time.month").sum()/rain[VAR].groupby("time.month").sum()
    state=xr.Dataset({"monthly_ratio":ratio.squeeze(("lat","lon"),drop=True)},attrs=dict(
        calibration_source_id=SIM,training_end=str(rain.time.values[-1])))
    p=UnifiedAlgorithmPipeline(REG)
    later_station=dataset("D",42,daily=True,station=True,earliest=LATER)
    raw_station=algorithm_context(later_station,with_target=False,fitted_state=state)
    node=dict(id="second",algorithm=MONTHLY,parents=["source:0"],parameters={})
    independent=p.run_graph(raw_station,dict(nodes=[node],output="second"),auto_bridge=False).data.dataset
    assert independent.attrs["calibration_signature"]=="prior_series_monthly_ratio"
    factors=1.12+.01*later_station.time.dt.month.values
    np.testing.assert_allclose(independent[VAR].values[:,0,0],later_station[VAR].values[:,0,0]*factors)
    ctx=replace(runtime(app,locator,**params),observations=obs)
    first=dict(id="first",algorithm=a,parents=["source:0"],parameters={})
    out=p.run_graph(ctx,dict(nodes=[first],output="first"),auto_bridge=False).data.dataset
    assert out.attrs["bias_adjustment_applied"]==a and np.isfinite(out[VAR]).all()
    assert float(abs(out[VAR]-app[VAR]).max())>.05
    # Applying both corrections to the same distribution is blocked before
    # the independent B-control coefficients may be applied to A's product.
    b={**node,"parents":["first"]}
    with pytest.raises(ValueError,match="second bias correction"):
        p.run_graph(ctx,dict(nodes=[first,b],output="second"),auto_bridge=False)
    trial=replace(ctx,sources=(EcoDataBundle(out),),parameters={**ctx.parameters,"fitted_state":state})
    block=REG.get(MONTHLY).compatibility(trial)
    assert not block.eligible and "Already calibrated distribution has no matching training pair" in block.reasons

@pytest.mark.parametrize("ordinal,a",A)
def test_scanner_auto_adds_the_single_station_bridge_and_locks_an_unscored_phase(tmp_path,ordinal,a):
    from ecodata.desktop import field_workflows
    from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources
    app,hist,gauge,_=fixture()
    target=GEO.assign(target_mesh=(("lat","lon"),np.ones((3,3)),dict(units="1")))
    for name,ds in dict(app=app,hist=hist,gauge=gauge,geometry=target).items():
        ds.to_netcdf(tmp_path/(name+".nc"))
    scan,_=Scanner().scan(tmp_path)
    ids,checked={},{}
    for i,r in enumerate(scan["rows"],1):
        needed="target_mesh" if r["name"]=="geometry.nc" else VAR
        j,f=next((j,f) for j,f in enumerate(r["fields"],1) if f["name"]==needed)
        fid=f"D{i}.F{j}";ids[r["name"]]=fid
        checked[fid]=dict(variable_name=needed,header=f.get("original_header",needed))
    proto=make_field_workflow_protocol(scan,{"fields":[ids["app.nc"],ids["geometry.nc"]]},
                                     {"target_unit":"mm/day"},checked)
    include_training_resources(scan,proto,checked)
    g=assembled(a,replay=False,with_bridge=False)
    g["nodes"][0]["parents"]=[ids["app.nc"]]
    row=field_workflow_option(dict(graph=g,resource_bindings={"target_grid":ids["geometry.nc"]}),
                              dict(id="batch009-station-affine",field_workflow_protocol=proto))
    assert [x["algorithm"] for x in row["graph"]["nodes"]]==[a,BRIDGE,B]
    assert row["automatic_connections"][-1]["fields"]==dict(historical_simulation=ids["hist.nc"],
                                                                training_reference=ids["gauge.nc"])
    field_workflows.verify(scan,[row])
    assert row["field_trial_passed"],row["field_trials"]
    lock=scan["_workflow_sample_locks"][(row["task"],VAR)]
    assert len(lock.days)==9 and set(lock.days).isdisjoint(*scan["_workflow_development_days"].values())
    final=field_workflows.selected_result(scan,row)
    report=final["original_report"][0]
    assert report["resources"]["prior_graph_replay"]["operations"]==[a,BRIDGE]
    assert report["resources"]["prior_graph_replay"]["training_records"]==70
    assert report["formal_acceptance"]["score"]["status"]=="not_scored"
    with xr.open_dataset(BytesIO(final["files"][0][1])) as out:
        np.testing.assert_allclose(out[VAR].values[:,0,0],scale_oracle(app,hist,gauge,a)[0],rtol=0,atol=1e-10)
        np.testing.assert_array_equal(out.time_bounds.values,app.time_bounds.values)
