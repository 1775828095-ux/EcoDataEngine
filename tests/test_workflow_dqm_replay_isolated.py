from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from test_workflow_prior_gap49 import rain, VAR

REG = platform_registry()
COORDS = ([30.1,30.2],[110.2,110.3])
APP_START, HISTORY_START = "2023-01-01", "2021-01-01"


def cases():
    # Two independent earlier data generators, recurring calendar support but no
    # application values or protected reference participate in training.
    t = np.arange(365)
    seasonal = np.sin(2*np.pi*t/365.)
    history = 14 + 4*seasonal + 1.3*np.sin(.68*t) + .007*t
    observations = 16 + 4.8*seasonal + 1.1*np.sin(.79*t+.6) + .004*t
    application = 15 + 4.2*seasonal + 1.3*np.sin(.57*t) + .01*t
    return (rain(APP_START,365,COORDS,application),
            rain(HISTORY_START,365,COORDS,history, role="historical_simulation"),
            rain(HISTORY_START,365,COORDS,observations, role="training_reference"))


def convert_metres(dataset):
    out = dataset.copy(deep=True)
    out[VAR] *= .001
    out[VAR].attrs = dict(dataset[VAR].attrs, units="m/day")
    return out


def old_context(app, hist, reference):
    arrays = dict(historical_simulation=hist[VAR].assign_attrs(split="train"),
                  training_reference=reference[VAR].assign_attrs(split="train"))
    return AlgorithmContext((EcoDataBundle(app),), VAR, "continuous", parameters=arrays,
                            model_constraints={"unit":"mm/day"})


def nodes(operation, params, *, replay=False):
    return dict(nodes=[
        dict(id="a",algorithm=operation,parents=["source:0"],parameters=params),
        dict(id="b",algorithm="bias.xsdba_dqm",parents=["a"],parameters=dict(
            nquantiles=20, **({"replay_training_prefix":True} if replay else {})))],output="b")


def assert_roundtrip(ds, expected_count, tmp_path):
    assert ds[VAR].shape == (expected_count,2,2)
    assert np.isfinite(ds[VAR]).all()
    assert ds.attrs["bias_adjustment_applied"] == "bias.xsdba_dqm"
    path = tmp_path/"reopened.nc"
    ds.to_netcdf(path)
    with xr.open_dataset(path) as opened:
        np.testing.assert_allclose(opened[VAR],ds[VAR])
        np.testing.assert_array_equal(opened.time,ds.time)


@pytest.mark.parametrize("operation",["units.harmonize","bridge.select_time"])
def test_current_engine_can_use_manually_scoped_independent_pairs(operation,tmp_path):
    app,hist,obs = cases()
    if operation.startswith("units"):
        # Native application and native simulation same raw support, convert A
        # and directly give B a properly transformed independent sim and obs.
        app=convert_metres(app)
        params={"target_unit":"mm/day"}
        count=365
    else:
        pos = slice(90,274,2)
        params={"timestamps":[str(pd.Timestamp(t)) for t in app.time.values[pos]]}
        hist,obs = hist.isel(time=pos),obs.isel(time=pos)
        count=len(params["timestamps"])
    output = UnifiedAlgorithmPipeline(REG).compose(old_context(app,hist,obs),nodes(operation,params))
    assert output.report["connection"]["status"] == "QUALITY_ACCEPTED"
    assert_roundtrip(output.data.dataset,count,tmp_path)
    expected = obs.sizes["time"]
    report = next(t for t in output.report["trace"] if t["operation"]=="bias.xsdba_dqm")
    assert report["outputs"]["field"]["metadata"]["report"]["training_samples"] == expected
    dry = old_context(app,hist,obs)
    dry = replace(dry, parameters={})
    with pytest.raises(Exception,match="training_reference"):
        UnifiedAlgorithmPipeline(REG).compose(dry, nodes(operation,params),auto_bridge=False)


@pytest.mark.parametrize("operation",["units.harmonize","bridge.select_time"])
def test_isolated_new_replay_matches_an_independent_oracle_and_blocks_skipping(operation,tmp_path):
    from ecodata.algorithms.prior_graph_replay import SELECTION_POLICY

    app,hist,obs = cases()
    if operation.startswith("units"):
        app, raw_hist = convert_metres(app), convert_metres(hist)
        expected_count = 365
        params={"target_unit":"mm/day"}
    else:
        pos=slice(90,274,2)
        params={"timestamps":[str(pd.Timestamp(t)) for t in app.time.values[pos]]}
        raw_hist = hist.assign_attrs(ecodata_training_window_policy=SELECTION_POLICY)
        obs = obs.assign_attrs(ecodata_training_window_policy=SELECTION_POLICY)
        expected_count = len(params["timestamps"])
    bindings=dict(prior_resources={"historical_simulation":raw_hist,"training_reference":obs})
    context = replace(old_context(app,hist,obs), parameters=bindings)
    registered = UnifiedAlgorithmPipeline(REG)
    result = registered.compose(context,nodes(operation,params,replay=True),auto_bridge=False)
    receipt = next(t for t in result.report["trace"] if t["operation"]=="bias.xsdba_dqm")["outputs"]["field"]["metadata"]
    evidence = receipt["task_resources"]["prior_graph_replay"]
    assert evidence["operations"] == [operation] and evidence["training_records"]==expected_count
    assert evidence["training_start"].startswith("2021") and evidence["original_application_start"].startswith("2023")
    assert not evidence["used_application_values_for_fitting"]
    assert_roundtrip(result.data.dataset,expected_count,tmp_path)
    original_reference = obs
    if operation=="bridge.select_time":
        assert not evidence["time_selection"]["application_timestamps_reused"]
        hist,obs = hist.isel(time=pos),obs.isel(time=pos)
        raw_hist = raw_hist.assign_attrs(ecodata_training_window_policy="")
        reason = "same declared UTC calendar subset policy"
    else:
        raw_hist = raw_hist.assign_attrs(source_id="wrong-unrelated-product")
        reason = "before|Earlier simulation must have the original application source_id"
    manual = registered.compose(old_context(app,hist,obs),nodes(operation,params),auto_bridge=False)
    np.testing.assert_allclose(result.data.dataset[VAR],manual.data.dataset[VAR],atol=1e-9)
    faulty = replace(context,parameters=dict(prior_resources={"historical_simulation":raw_hist,"training_reference":original_reference}))
    with pytest.raises(Exception,match=reason):
        registered.compose(faulty,nodes(operation,params,replay=True),auto_bridge=False)


@pytest.mark.parametrize("operation",["units.harmonize","bridge.select_time"])
def test_isolated_desktop_auto_binds_history_and_exports_dqm(tmp_path, operation):
    from ecodata.algorithms.prior_graph_replay import SELECTION_POLICY
    from ecodata.desktop import field_workflows
    from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources

    app,hist,obs = cases()
    if operation.startswith("units"):
        app,hist=convert_metres(app),convert_metres(hist)
        params={"target_unit":"mm/day"}
        count=365
    else:
        hist,obs=[dataset.assign_attrs(ecodata_training_window_policy=SELECTION_POLICY) for dataset in (hist,obs)]
        positions = slice(90,274,2)
        params={"timestamps":[str(pd.Timestamp(t)) for t in app.time.values[positions]]}
        count=len(params["timestamps"])
    for dataset,title in zip((app,hist,obs),("app","hist","ref")):
        dataset.to_netcdf(tmp_path/(title+".nc"))
    scanned,_=Scanner().scan(tmp_path)
    ids,approved={},{}
    for i,row in enumerate(scanned["rows"],1):
        j,field=next((j,field) for j,field in enumerate(row["fields"],1) if field["name"]==VAR)
        fid=f"D{i}.F{j}"
        ids[row["name"]]=fid
        approved[fid]=dict(variable_name=VAR,header=field.get("original_header",VAR))
    protocol=make_field_workflow_protocol(scanned,{"fields":[ids["app.nc"]]}, {"target_unit":"mm/day"}, approved)
    include_training_resources(scanned,protocol,approved)
    graph=nodes(operation,params)
    graph["nodes"][0]["parents"]=[ids["app.nc"]]
    option=field_workflow_option(dict(graph=graph),dict(id="official-dqm",field_workflow_protocol=protocol))
    assert option["resource_bindings"]=={"historical_simulation":ids["hist.nc"],"training_reference":ids["ref.nc"]}
    assert option["graph"]["nodes"][1]["parameters"]["replay_training_prefix"]
    exported, _, report = field_workflows.execute(scanned,option,full=True,registry=REG)
    assert report["quality"]=="QUALITY_ACCEPTED" and report["output_read_back"]
    evidence=report["resources"]["prior_graph_replay"]
    assert evidence["training_records"]==count
    with xr.open_dataset(BytesIO(exported[1])) as opened:
        assert opened[VAR].shape==(count,2,2)
        assert np.isfinite(opened[VAR]).all()
        assert opened[VAR].attrs["units"]=="mm/day"
