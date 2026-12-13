"""Batch 6 #24/#84/#94 real bilinear history, and #09 double adjustment stop."""
from io import BytesIO
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop import field_workflows
from ecodata.desktop.pair_processing import artifact
from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from ecodata.desktop.workflow_alternatives import include_training_resources

VAR="temperature"
SIM="actual-decimal-mesh-temperature-model"
CASES=[(24,"spatial.regrid.bilinear","bias.xsdba_dqm"),(84,"spatial.bilinear","bias.xsdba_dqm"),
       (94,"spatial.regrid.bilinear","bias.xsdba_qdm")]
LAT=(30.10,30.30,30.50,30.70,30.90)
LON=(110.05,110.25,110.45,110.65,110.85,111.05)
TARGET_LAT=(30.19,30.47,30.82)
TARGET_LON=(110.16,110.39,110.77)
REG=platform_registry()

def data(begin,n,role):
    t=pd.date_range(begin,periods=n)
    lat,lon=(LAT,LON) if role in {"application","historical_simulation"} else (TARGET_LAT,TARGET_LON)
    y,x=np.meshgrid(np.asarray(lat)-30.,np.asarray(lon)-110.,indexing="ij")
    i=np.arange(n,dtype=float)
    # All surfaces use documented coordinates from their own sources. The
    # measured target is specified independently, not a copy of A's output.
    baseline=282.3+.76*np.sin(i*.31)+.23*np.cos(i*.11)+.014*i
    if role=="application":baseline=baseline+.17*np.sin(i*.1)+.22
    if role in ("training_reference","holdout"):
        baseline=283.5+.90*np.sin(i*.32+.25)+.3*np.cos(i*.12)+.015*i
    values=baseline[:,None,None]+.7*y[None]+.37*x[None]+.23*x[None]*y[None]
    if role in ("training_reference","holdout"):
        values+=.31*(x[None]**2)+.16*y[None]
    attrs=dict(units="K",data_kind="continuous",physical_variable="air_temperature",
               physical_definition="UTC daily mean air temperature represented at named mesh centers",
               standard_name="air_temperature",spatial_semantics="grid_estimate",temporal_semantics="interval_mean",time_basis="UTC")
    ds=xr.Dataset({VAR:(("time","lat","lon"),values,attrs),
                   "time_bounds":(("time","bounds"),np.column_stack([t.values,(t+pd.Timedelta(days=1)).values]))},
                   coords=dict(time=t,lat=list(lat),lon=list(lon)),attrs=dict(crs="EPSG:4326",time_basis="UTC",source_id=SIM))
    if role in {"historical_simulation","training_reference"}:
        ds.attrs.update(split="train",ecodata_resource_role=role,ecodata_resource_for=SIM,ecodata_resource_variable=VAR)
    if role=="training_reference":
        ds.attrs.update(source_id="independent-earlier-measurement-grid",ecodata_resource_provenance="measured")
    if role=="holdout":
        ds.attrs.update(source_id="independent-locked-mesh-fixture",source_role="independent_validation",split="holdout")
    ds.time.attrs.update(standard_name="time",bounds="time_bounds")
    ds.time.encoding["units"]=ds.time_bounds.encoding["units"]="days since 2000-01-01"
    return ds

def geometry(crs="EPSG:4326",lat=TARGET_LAT):
    return xr.Dataset(coords=dict(lat=list(lat),lon=list(TARGET_LON)),attrs=dict(crs=crs))

def fixture():
    return (data("2025-06-01",42,"application"),data("2023-06-01",70,"historical_simulation"),
            data("2023-06-01",70,"training_reference"),data("2025-06-01",42,"holdout"))

def graph(a,b=None,phase_replay=False,root="source:0"):
    upstream=dict(id="upstream",algorithm=a,parents=[root],parameters={})
    nodes=[upstream]
    if b:
        params=dict(nquantiles=10,adjustment_kind="+")
        if phase_replay:params["replay_training_prefix"]=True
        nodes.append(dict(id="adjust",algorithm=b,parents=["upstream"],parameters=params))
    return dict(nodes=nodes,output=nodes[-1]["id"])

def ctx(ds,geo=None,priors=None,**params):
    geo=geometry() if geo is None else geo
    if priors is not None:params["prior_resources"]=dict(historical_simulation=priors[0],training_reference=priors[1])
    return AlgorithmContext((EcoDataBundle(ds),),VAR,"continuous",
          target_lat=tuple(geo.lat.values),target_lon=tuple(geo.lon.values),
          model_constraints=dict(unit="K"),parameters=dict(target_grid=geo,**params))

def run(ds,g,**kwargs):return UnifiedAlgorithmPipeline(REG).run_graph(ctx(ds,**kwargs),g,auto_bridge=False)

def exact_spatial_oracle(src):
    return src[VAR].interp(lat=list(TARGET_LAT),lon=list(TARGET_LON),method="linear")

def manual_params(history,measured,a):
    transformed=run(history,graph(a)).data.dataset
    np.testing.assert_allclose(transformed[VAR].values,exact_spatial_oracle(history).values,rtol=0,atol=1e-10)
    xr.testing.assert_equal(transformed.time_bounds,measured.time_bounds)
    return dict(historical_simulation=transformed[VAR].assign_attrs(split="train"),
                training_reference=measured[VAR].assign_attrs(split="train"),calibration_source_id=SIM)

def checked(folder,data_sets,g):
    target=geometry().assign(target_mesh=(("lat","lon"),np.ones((3,3)),dict(units="1")))
    for name,ds in {**data_sets,"geometry":target}.items():ds.to_netcdf(folder/(name+".nc"))
    scan,_=Scanner().scan(folder)
    ids,checked={},{}
    for i,r in enumerate(scan["rows"],1):
        needed="target_mesh" if r["name"]=="geometry.nc" else VAR
        j,f=next((j,f) for j,f in enumerate(r["fields"],1) if f["name"]==needed)
        fid=f"D{i}.F{j}";ids[r["name"]]=fid
        checked[fid]=dict(variable_name=needed,header=f.get("original_header",needed))
    proto=make_field_workflow_protocol(scan,{"fields":[ids[k] for k in ("app.nc","geometry.nc","holdout.nc")]},
                                     {"target_unit":"K"},checked)
    include_training_resources(scan,proto,checked)
    g["nodes"][0]["parents"]=[ids["app.nc"]]
    row=field_workflow_option(dict(graph=g,resource_bindings={"target_grid":ids["geometry.nc"]}),
                              dict(id="batch006-calibration",field_workflow_protocol=proto))
    assert row["automatic_connections"][-1]["fields"]=={
        "historical_simulation":ids["hist.nc"],"training_reference":ids["earlier-measured.nc"]}
    assert row["graph"]["nodes"][-1]["parameters"]["replay_training_prefix"] is True
    return scan,row

@pytest.mark.parametrize("ordinal,a,b",CASES)
def test_prepared_whole_registered_graph_has_genuine_matching_earlier_fields(ordinal,a,b):
    app,prior,ref,_=fixture()
    params=manual_params(prior,ref,a)
    result=run(app,graph(a,b),**params)
    out=result.data.dataset
    assert result.report["connection"]["status"]=="QUALITY_ACCEPTED"
    assert out[VAR].shape==(42,3,3) and np.isfinite(out[VAR]).all()
    assert [x["algorithm"] for x in result.report["graph"]["nodes"]]==[a,b]
    assert not np.allclose(out[VAR].values,exact_spatial_oracle(app).values)
    file,_=artifact(out,"registered-bilinear-quantile.nc",VAR)
    with xr.open_dataset(BytesIO(file[1])) as reopened:
        xr.testing.assert_allclose(reopened[VAR],out[VAR])
        np.testing.assert_array_equal(reopened.time_bounds.values,app.time_bounds.values)

@pytest.mark.parametrize("ordinal,a,b",CASES)
def test_actual_scanner_desktop_auto_replays_history_and_validates_locked_corrected_product(tmp_path,ordinal,a,b):
    app,prior,ref,held=fixture()
    scan,row=checked(tmp_path,dict(app=app,hist=prior,**{"earlier-measured":ref},holdout=held),graph(a,b))
    field_workflows.verify(scan,[row])
    assert row["field_trial_passed"],row["field_trials"]
    lock=scan["_workflow_sample_locks"][(row["task"],VAR)]
    assert set(lock.days).isdisjoint(*scan["_workflow_development_days"].values())
    result=field_workflows.selected_result(scan,row)
    report=result["original_report"][0]
    assert report["formal_acceptance"]["score"]["status"]=="scored"
    assert report["formal_acceptance"]["score"]["pairs"]==len(lock.days)*9
    proof=report["resources"]["prior_graph_replay"]
    assert proof["operations"]==[a] and proof["training_records"]==70
    assert not proof["used_application_values_for_fitting"]
    assert proof["bilinear_geometry"]["no_extrapolation"]
    assert proof["bilinear_geometry"]["output_shape"]==[3,3]
    assert proof["historical_source_id"]==SIM and proof["observed_source_id"]!=SIM
    manual=run(app,graph(a,b),**manual_params(prior,ref,a)).data.dataset
    with xr.open_dataset(BytesIO(result["files"][0][1])) as reopened:
        xr.testing.assert_allclose(reopened[VAR],manual[VAR],atol=1e-9)
        np.testing.assert_array_equal(reopened.time_bounds.values,app.time_bounds.values)
    # Make A numerically change at an actual contributing native cell without
    # moving the target or changing fitting data. The exact B must respond.
    moved=app.copy(deep=True);moved[VAR].values[7,2,2]+=2.0
    prefix_delta=exact_spatial_oracle(moved)-exact_spatial_oracle(app)
    assert float(abs(prefix_delta).max())>.1
    changed=run(moved,graph(a,b,True),priors=(prior,ref)).data.dataset
    assert float(abs(changed[VAR]-manual[VAR]).max())>1e-4

@pytest.mark.parametrize("problem,reason",[
 ("wrong_early_grid","support coordinates differ"),
 ("wrong_reference_grid","support coordinates differ"),
 ("point_reference","matching spatial_semantics"),
 ("mismatched_crs","same declared geographic CRS"),
 ("aggregate","same duration|interval bounds"),
 ("nonfinite","complete numeric paired"),
 ("no_geometry_proof","explicit geometry-only target"),
 ("extrapolate","outside original coordinate centers|finite"),
])
def test_reject_wrong_finite_support_or_unchecked_geometry_before_quantile_fit(problem,reason):
    app,prior,ref,_=fixture()
    target=geometry()
    if problem=="wrong_early_grid":prior=prior.assign_coords(lon=prior.lon+.02)
    if problem=="wrong_reference_grid":ref=ref.assign_coords(lat=ref.lat+.015)
    if problem=="point_reference":ref[VAR].attrs["spatial_semantics"]="point"
    if problem=="mismatched_crs":target=geometry(crs="EPSG:3857")
    if problem=="aggregate":ref["time_bounds"].values[:,1]-=np.timedelta64(6,"h")
    if problem=="nonfinite":ref[VAR].values[5,0,0]=np.nan
    if problem=="no_geometry_proof":target=geometry();target.attrs.clear()
    if problem=="extrapolate":target=geometry(lat=(30.08,30.47,30.82))
    with pytest.raises(Exception,match=reason):
        run(app,graph(CASES[0][1],CASES[0][2],True),geo=target,priors=(prior,ref))

def test_09_already_adjusted_dqm_cannot_be_adjusted_by_dynamic_regime():
    app,prior,ref,_=fixture()
    a,b=CASES[0][1:]
    params=manual_params(prior,ref,a)
    actual=run(app,graph(a,b),**params).data.dataset
    assert actual.attrs["bias_adjustment_applied"]==b
    secondary=REG.get("bias.dynamic_regime").compatibility(ctx(actual))
    assert not secondary.eligible and "second bias correction" in secondary.reasons[0]
    g=graph(a,b)
    g["nodes"].append(dict(id="second-adjustment",algorithm="bias.dynamic_regime",parents=["adjust"],parameters={}))
    g["output"]="second-adjustment"
    with pytest.raises(Exception,match="second bias correction|二次偏差订正"):
        run(app,g,**params)


@pytest.mark.parametrize("consumer,with_extra", [("bias.xsdba_dqm",False),("bias.xsdba_qdm",True)])
def test_new_proof_does_not_open_unrelated_dqm_or_unverified_multistage_replay(consumer,with_extra):
    from ecodata.algorithms.prior_graph_replay import compile_prefix
    records=dict(source=dict(operation="source",parents=[],parameters={"source":"source0"}),
        regrid=dict(operation="spatial.nearest" if consumer=="bias.xsdba_dqm" else "spatial.regrid.bilinear",parents=["source"],parameters={}),
        adjust=dict(operation=consumer,parents=["regrid"],parameters={"replay_training_prefix":True}))
    if with_extra:
        records["units"]=dict(operation="units.harmonize",parents=["source"],parameters={"target_unit":"K"})
        records["regrid"]["parents"]=["units"]
    with pytest.raises(ValueError,match="only for one explicit unit conversion"):
        compile_prefix(records,"adjust")
