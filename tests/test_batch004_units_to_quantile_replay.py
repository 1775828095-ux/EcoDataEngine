"""Batch 4 #54 / #84: preserve independent history provenance as units change."""
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop import field_workflows
from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from ecodata.desktop.workflow_alternatives import include_training_resources
from test_workflow_dqm_replay_isolated import cases, convert_metres, VAR


def scan_row(folder, algorithm, broken=None):
    app, hist, ref = cases()
    hold = app.copy(deep=True)
    hold[VAR].values[...] = 13 + .63 * hold[VAR].values + .3 * np.sin(np.arange(365))[:, None, None]
    hold = hold.assign_attrs(source_id="independent-acceptance-reference", source_role="independent_validation", split="holdout")
    app, native_hist = convert_metres(app), convert_metres(hist)
    if broken == "nonfinite":
        native_hist[VAR].values[60, 0, 0] = np.nan
    if broken == "wrong_support":
        native_hist = native_hist.assign_coords(lat=native_hist.lat + .1)
    for name, ds in dict(app=app, hist=native_hist, ref=ref, hold=hold).items():
        ds.to_netcdf(folder/(name+".nc"))
    scan, _ = Scanner().scan(folder)
    scan["workflow_min_acceptance_days"] = 65
    ids, approved = {}, {}
    for i,row in enumerate(scan["rows"], 1):
        j,field=next((j,f) for j,f in enumerate(row["fields"],1) if f["name"]==VAR)
        ident=f"D{i}.F{j}"
        ids[row["name"]]=ident
        approved[ident]=dict(variable_name=VAR,header=field.get("original_header",VAR))
    p=make_field_workflow_protocol(scan,{"fields":[ids["app.nc"],ids["hold.nc"]]}, {"target_unit":"mm/day"}, approved)
    include_training_resources(scan,p,approved)
    graph=dict(nodes=[dict(id="a",algorithm="units.harmonize",parents=[ids["app.nc"]],parameters={"target_unit":"mm/day"}),
                      dict(id="b",algorithm=algorithm,parents=["a"],parameters={"nquantiles":20})],output="b")
    row=field_workflow_option(dict(graph=graph),dict(id="batch004-unit-replay",field_workflow_protocol=p))
    assert row["graph"]["nodes"][1]["parameters"]["replay_training_prefix"] is True
    assert row["resource_bindings"] == {"historical_simulation": ids["hist.nc"], "training_reference": ids["ref.nc"]}
    assert row["acceptance_reference"]==ids["hold.nc"]
    return scan,row,app,hist,ref


@pytest.mark.parametrize("algorithm", ["bias.xsdba_eqm","bias.xsdba_qdm"])
def test_desktop_units_replay_then_quantile_method_on_separate_prior_and_heldout(tmp_path, algorithm):
    scan,row,app,hist,ref = scan_row(tmp_path,algorithm)
    field_workflows.verify(scan,[row])
    assert row["field_trial_passed"], row["field_trials"]
    lock=scan["_workflow_sample_locks"][(row["task"],VAR)]
    assert set(lock.days).isdisjoint(*scan["_workflow_development_days"].values())
    result=field_workflows.selected_result(scan,row)
    assert scan["_workflow_sample_locks"][(row["task"],VAR)]==lock
    report=result["original_report"][0]
    evidence=report["resources"]["prior_graph_replay"]
    assert evidence["operations"]==["units.harmonize"] and evidence["training_records"]==365
    assert evidence["training_start"].startswith("2021-") and not evidence["used_application_values_for_fitting"]
    assert report["formal_acceptance"]["score"]["status"]=="scored"
    assert report["formal_acceptance"]["score"]["pairs"]==4*len(lock.days)
    app[VAR].values[...] *= 1000.
    app[VAR].attrs=dict(hist[VAR].attrs)
    context=AlgorithmContext((EcoDataBundle(app),),VAR,"continuous",parameters=dict(
        training_reference=ref[VAR].assign_attrs(split="train"),historical_simulation=hist[VAR].assign_attrs(split="train")),
        model_constraints={"unit":"mm/day"})
    graph=dict(nodes=[dict(id="b",algorithm=algorithm,parents=["source:0"],parameters={"nquantiles":20})],output="b")
    direct=UnifiedAlgorithmPipeline(platform_registry()).run_graph(context,graph,auto_bridge=False).data.dataset
    with xr.open_dataset(BytesIO(result["files"][0][1])) as ds:
        assert ds[VAR].shape==(365,2,2) and np.isfinite(ds[VAR]).all()
        np.testing.assert_array_equal(ds.time,app.time)
        np.testing.assert_allclose(ds[VAR],direct[VAR],atol=1e-9)
        assert ds.attrs["bias_adjustment_applied"]==algorithm


@pytest.mark.parametrize(("bad","reason"),[("nonfinite","complete numeric paired"),("wrong_support","spatial support")])
def test_quantile_unit_replay_does_not_accept_incomplete_or_wrong_grid_history(tmp_path,bad,reason):
    scan,row,*_ = scan_row(tmp_path,"bias.xsdba_qdm",broken=bad)
    field_workflows.verify(scan,[row])
    assert not row["field_trial_passed"]
    assert reason in row["description"], row["field_trials"]


def test_qdm_does_not_inherit_the_other_methods_calendar_policy():
    from ecodata.algorithms.prior_graph_replay import compile_prefix
    records = {
        "raw":dict(operation="source",parents=[],parameters={"source":"source0"}),
        "choose":dict(operation="bridge.select_time",parents=["raw"],parameters={}),
        "adjust":dict(operation="bias.xsdba_qdm",parents=["choose"],parameters={"replay_training_prefix":True}),
    }
    with pytest.raises(ValueError,match="only for one explicit unit conversion"):
        compile_prefix(records,"adjust")
