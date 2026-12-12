"""Independent earlier hourly physical support, exact aggregation and subsequent raster sampling."""
from dataclasses import replace

import numpy as np
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph, netcdf, run
from test_batch027_affine_and_eqm_physical_routes import (physical_grid, pair, calibration,
    VAR, SEMANTIC, RESAMPLE, QDM)
from test_raster_pchip_scoped_interval import ctx

DQM="bias.xsdba_dqm"
EQM="bias.xsdba_eqm"
SCALING="bias.xsdba_scaling"
SHAPE_6H=("time","lat","lon")

def stage(A):
    return ("first",A,["source:0"],dict(target_time_frequency="6h"))

def bounds_pair(raw,model,reference):
    model=model.copy(deep=False).assign_attrs(split="train",ecodata_resource_role="historical_simulation",
        ecodata_resource_for=raw.attrs["source_id"],ecodata_resource_variable=VAR)
    reference=reference.copy(deep=False).assign_attrs(split="train",ecodata_resource_role="training_reference",
        ecodata_resource_for=raw.attrs["source_id"],ecodata_resource_variable=VAR,ecodata_resource_provenance="measured")
    return dict(historical_simulation=model,training_reference=reference)

def scenario():
    return (physical_grid("2025-07-01",144),physical_grid("2022-05-01",480),
            physical_grid("2022-05-01",480,reference=True))

@pytest.mark.parametrize("A,B",[(RESAMPLE,DQM),(RESAMPLE,EQM),(SEMANTIC,QDM),(SEMANTIC,SCALING),(SEMANTIC,DQM)])
def test_019_and_prior_014_actual_both_native_histories_replayed_no_raw_substitution(A,B):
    app,early,independent=scenario()
    node=stage(A)
    downstream=("bias",B,["first"],dict(nquantiles=10,adjustment_kind="+",replay_training_prefix=True))
    workflow=graph(node,downstream)
    prior=bounds_pair(app,early,independent)
    context=replace(ctx(app),parameters=dict(prior_resources=prior))
    fits=run(context,workflow)
    actual=fits.data.dataset
    assert fits.report["connection"]["status"]=="QUALITY_ACCEPTED"
    assert actual.attrs["bias_adjustment_applied"]==B and actual[VAR].shape==(24,6,6)
    assert np.isfinite(actual[VAR]).all()
    assert actual[VAR].attrs["temporal_semantics"]=="interval_mean"
    model=run(ctx(early),graph(node)).data.dataset
    observed=run(ctx(independent),graph(node)).data.dataset
    parent=run(ctx(app),graph(node)).data.dataset
    assert len(model.time)==len(observed.time)==80
    for source,aggregate in [(early,model),(independent,observed),(app,parent)]:
        np.testing.assert_allclose(aggregate[VAR],source[VAR].values.reshape(-1,6,6,6).mean(axis=1),
                                   atol=1e-9,rtol=0)
        edges=source.time_bounds.values
        np.testing.assert_array_equal(aggregate.time_bounds,np.column_stack([edges[::6,0],edges[5::6,1]]))
    assert model.attrs["source_id"]!=observed.attrs["source_id"]
    genuine=pair(app,model,observed)
    manual=run(replace(ctx(parent),parameters=genuine),graph(calibration(B))).data.dataset
    np.testing.assert_allclose(actual[VAR],manual[VAR],rtol=0,atol=1e-10)
    np.testing.assert_array_equal(actual.time_bounds,parent.time_bounds)
    assert np.max(abs(actual[VAR].values-parent[VAR].values))>1.
    moved=app.copy(deep=True);moved[VAR].values[17,2,3]+=1.1
    perturbed=run(replace(context,sources=(EcoDataBundle(moved),)),workflow).data.dataset
    moved_parent=run(ctx(moved),graph(node)).data.dataset
    delta_parent=(moved_parent[VAR]-parent[VAR]).values
    assert np.argwhere(abs(delta_parent)>1e-12).tolist()==[[2,2,3]]
    expected=run(replace(ctx(moved_parent),parameters=genuine),graph(calibration(B))).data.dataset
    np.testing.assert_allclose(perturbed[VAR],expected[VAR],rtol=0,atol=1e-10)
    assert abs((perturbed[VAR]-actual[VAR]).values[2,2,3])>.04
    varied=independent.copy(deep=True);varied[VAR].values[:]+=.6
    measured_change=run(replace(context,parameters=dict(prior_resources=bounds_pair(app,early,varied))),workflow).data.dataset
    np.testing.assert_allclose(measured_change[VAR]-actual[VAR],.6,rtol=0,atol=5e-8)
    no_replay=("bias",B,["first"],dict(nquantiles=10,adjustment_kind="+"))
    with pytest.raises(ValueError,match="raw or pre-bound arrays are not interval evidence"):
        run(replace(ctx(app),parameters=pair(app,early,independent)),graph(node,no_replay))
    netcdf(actual,VAR)

@pytest.mark.parametrize("invalid,reason",[
    ("partial","complete native UTC hourly"),
    ("gap","full aligned 6-hour UTC"),
    ("same_source","independent source_id"),
    ("future","end before the original"),
    ("raw_6h","complete native UTC hourly|full aligned 6-hour UTC"),
    ("renamed_reference","different actual clocks|identical actual clocks"),
])
def test_semantic_prior_does_not_add_unobserved_hours_or_read_protected_values(invalid,reason):
    app,early,independent=scenario()
    if invalid=="partial": early,independent=early.isel(time=slice(1,None)),independent.isel(time=slice(1,None))
    if invalid=="gap":
        keep=np.r_[np.arange(120),np.arange(126,480)]
        early,independent=early.isel(time=keep),independent.isel(time=keep)
    if invalid=="same_source": independent.attrs["source_id"]=early.attrs["source_id"]
    if invalid=="future":
        early=physical_grid("2025-07-01",480)
        independent=physical_grid("2025-07-01",480,reference=True)
    if invalid=="raw_6h":
        early,independent=(run(ctx(source),graph(stage(RESAMPLE))).data.dataset for source in (early,independent))
    if invalid=="renamed_reference":
        independent=physical_grid("2022-06-01",480,reference=True)
    c=replace(ctx(app),parameters=dict(prior_resources=bounds_pair(app,early,independent)))
    b=("adjust",DQM,["first"],dict(nquantiles=10,replay_training_prefix=True))
    with pytest.raises(ValueError,match=reason):
        run(c,graph(stage(RESAMPLE),b))


def test_independent_native_hourly_measurements_at_every_exact_mesh_centre():
    app,early,independent=scenario()
    independent[VAR].attrs["spatial_semantics"]="point"
    b=("adjust",DQM,["first"],dict(nquantiles=10,replay_training_prefix=True))
    workflow=graph(stage(RESAMPLE),b)
    result=run(replace(ctx(app),parameters=dict(prior_resources=bounds_pair(app,early,independent))),workflow)
    evidence=result.report["resource_preparation"]["prior_graph_replay"]
    assert evidence["all_measurement_positions_match_model_centres"]
    assert evidence["independent_reference_support"]=="point"
    out=result.data.dataset
    assert out[VAR].attrs["spatial_semantics"]=="grid_estimate"
    wrong=independent.assign_coords(lon=independent.lon+.01)
    with pytest.raises(ValueError,match="coordinates differ"):
        run(replace(ctx(app),parameters=dict(prior_resources=bounds_pair(app,early,wrong))),workflow)

@pytest.mark.parametrize("A,B",[(RESAMPLE,DQM),(RESAMPLE,EQM),(SEMANTIC,QDM),(SEMANTIC,SCALING),(SEMANTIC,DQM)])
def test_scanner_automatic_binds_independent_hourlies_and_locks_true_six_hour_output(tmp_path,A,B):
    from io import BytesIO
    from ecodata.desktop import field_workflows
    from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources

    app=physical_grid("2025-07-01",30*24)
    historical=physical_grid("2022-05-01",480)
    prior_reference=physical_grid("2022-05-01",480,reference=True)
    # This untouched measured reference is independently averaged from its
    # own observations before admission to the locked scoring phase.
    raw_acceptance=physical_grid("2025-07-01",30*24,reference=True)
    acceptance=run(ctx(raw_acceptance),graph(stage(A))).data.dataset
    acceptance.attrs.update(source_id="independent-locked-acceptance-6h",source_role="independent_validation",split="holdout")
    resources=bounds_pair(app,historical,prior_reference)
    for name,source in {"app":app,"holdout":acceptance,**resources}.items():
        ds=source.copy(deep=False)
        ds.time.encoding["units"]=ds.time_bounds.encoding["units"]="hours since 2000-01-01"
        ds.to_netcdf(tmp_path/(name+".nc"))
    scan,_=Scanner().scan(tmp_path)
    ids,checked={},{}
    for i,row in enumerate(scan["rows"],1):
        j,f=next((j,f) for j,f in enumerate(row["fields"],1) if f["name"]==VAR)
        fid=f"D{i}.F{j}";ids[row["name"]]=fid
        checked[fid]=dict(variable_name=VAR,header=f.get("original_header",VAR))
    proto=make_field_workflow_protocol(scan,{"fields":[ids["app.nc"],ids["holdout.nc"]]},
                                      {"target_unit":"K","target_time_frequency":"6h"},checked)
    include_training_resources(scan,proto,checked)
    upstream=("first",A,[ids["app.nc"]],dict(target_time_frequency="6h"))
    adjust=("bias",B,["first"],dict(nquantiles=10,adjustment_kind="+"))
    row=field_workflow_option(dict(graph=graph(upstream,adjust)),
                              dict(id="batch028-calendar-support",field_workflow_protocol=proto))
    assert row["automatic_connections"][-1]["fields"]=={
        "historical_simulation":ids["historical_simulation.nc"],"training_reference":ids["training_reference.nc"]}
    field_workflows.verify(scan,[row])
    assert row["field_trial_passed"],row["field_trials"]
    lock=scan["_workflow_sample_locks"][(row["task"],VAR)]
    assert set(lock.days).isdisjoint(*scan["_workflow_development_days"].values())
    output=field_workflows.selected_result(scan,row)
    report=output["original_report"][0]
    formal=report["formal_acceptance"]["score"]
    assert formal["status"]=="scored" and formal["pairs"]==len(lock.days)*4*36
    proof=report["resources"]["prior_graph_replay"]
    assert proof["historical_input_records"]==480 and proof["training_records"]==80
    assert proof["observed_source_id"]==prior_reference.attrs["source_id"]!=acceptance.attrs["source_id"]
    assert proof["replayed_both_independent_inputs"] and not proof["used_application_values_for_fitting"]
    direct=run(replace(ctx(app),parameters=dict(prior_resources=resources)),graph(stage(A),(
        "bias",B,["first"],dict(adjust[3],replay_training_prefix=True)))).data.dataset
    with xr.open_dataset(BytesIO(output["files"][0][1])) as valid:
        np.testing.assert_array_equal(valid.time_bounds,direct.time_bounds)
        xr.testing.assert_allclose(valid[VAR],direct[VAR],atol=1e-9)
