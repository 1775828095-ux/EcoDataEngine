"""The same checked graph contract is used for manual and DeepSeek workflow proposals."""
from copy import deepcopy

import pytest

from ecodata.desktop.manual_workflows import decode
from ecodata.desktop.recommendations import field_workflow_option
from ecodata.desktop.workflow_resources import WORKFLOW_RESOURCE_ROLES


def setup():
    sources = [
        dict(id="source:0", field_id="D1.F1", variable="temperature", protected=False),
        dict(id="source:1", field_id="D2.F1", variable="value", role="measured", protected=False,
             binding_use="supporting_resource_only", resource_role="observations"),
        dict(id="source:2", field_id="D3.F1", variable="temperature", role="validation_reference", protected=True),
        dict(id="source:3", field_id="D4.F1", variable="temperature", protected=False,
             binding_use="supporting_resource_only", resource_role="historical_simulation"),
        dict(id="source:4", field_id="D5.F1", variable="temperature", protected=False,
             binding_use="supporting_resource_only", resource_role="training_reference"),
    ]
    task=dict(id="check:1", field_workflow_protocol=dict(binding_status="bound", source_count=len(sources), sources=sources,
                                                       resource_roles=list(WORKFLOW_RESOURCE_ROLES)))
    left=dict(id="a", algorithm="units.harmonize", parents=["D1.F1"], parameters={"target_unit":"K"})
    return task,left


def test_checked_station_parent_can_feed_only_the_measured_port():
    task,left=setup()
    residual=dict(id="b", algorithm="fusion.residual", parents=["a","D2.F1"], parameters={})
    entry=dict(task=task["id"],graph=dict(nodes=[left,residual],output="b"))
    parsed=decode([entry],[task])
    assert parsed["field_workflow_rejections"]==[]
    row,=parsed["field_workflows"]
    assert row["graph"]["nodes"][-1]["parents"]==["a","source:1"]
    assert row["scope"]["variable"]=="temperature"
    assert row["acceptance_reference"]=="D3.F1"
    case=deepcopy(entry)
    case["graph"]["nodes"][1]["parents"]=["D2.F1","a"]
    with pytest.raises(ValueError,match="second parent"):
        field_workflow_option(case,task)
    case=deepcopy(entry)
    case["graph"]["nodes"][0]["parents"]=["D2.F1"]
    with pytest.raises(ValueError,match="second parent"):
        field_workflow_option(case,task)


def test_historical_replay_requires_distinct_checked_training_roots():
    task,left=setup()
    bias=dict(id="b",algorithm="bias.xsdba_scaling",parents=["a"],
              parameters={"replay_training_prefix":True})
    entry=dict(task=task["id"],graph=dict(nodes=[left,bias],output="b"))
    with pytest.raises(ValueError,match="先期资料"):
        field_workflow_option(entry,task)
    entry["resource_bindings"]=dict(training_reference="D3.F1",historical_simulation="D4.F1")
    with pytest.raises(ValueError,match="受保护评分字段"):
        field_workflow_option(entry,task)
    entry["resource_bindings"]["training_reference"]="D5.F1"
    row=field_workflow_option(entry,task)
    assert row["graph"]["nodes"][-1]["parameters"]["replay_training_prefix"] is True
    assert row["resource_bindings"]==dict(training_reference="D5.F1",historical_simulation="D4.F1")


def test_platform_auto_completes_one_checked_observation_port_without_manual_parent():
    task,left=setup()
    residual=dict(id="b",algorithm="fusion.residual",parents=["a"],parameters={})
    # A resolved station explicitly linked to the real background, not a model-supplied guess.
    from ecodata.desktop.workflow_auto_ports import identity
    sources=task["field_workflow_protocol"]["sources"]
    sources[0]["application_source_identity"]=identity("native-grid")
    sources[1].update(ecodata_resource_for="native-grid",ecodata_resource_variable="temperature")
    row=field_workflow_option(dict(graph=dict(nodes=[left,residual],output="b")),task)
    assert row["graph"]["nodes"][-1]["parents"]==["a","source:1"]
    assert row["automatic_connections"]==[dict(node="b",role="measured_station_parent",field="D2.F1")]
    sources.append(dict(sources[1],id="source:5",field_id="D6.F1"))
    task["field_workflow_protocol"]["source_count"]=6
    with pytest.raises(ValueError,match="找到多份"):
        field_workflow_option(dict(graph=dict(nodes=[left,residual],output="b")),task)
    sources[-1]["ecodata_resource_for"]="another-model"
    sources[1]["protected"]=True
    with pytest.raises(ValueError,match="没有找到合格资料"):
        field_workflow_option(dict(graph=dict(nodes=[left,residual],output="b")),task)


def test_platform_auto_binds_historical_pair_and_turns_on_replay():
    task,left=setup()
    from ecodata.desktop.workflow_auto_ports import identity
    sources=task["field_workflow_protocol"]["sources"]
    sources[0]["application_source_identity"]=identity("native-grid")
    for item in sources[3:]:
        item.update(ecodata_resource_for="native-grid",ecodata_resource_variable="temperature")
    bias=dict(id="b",algorithm="bias.xsdba_scaling",parents=["a"],parameters={})
    row=field_workflow_option(dict(graph=dict(nodes=[left,bias],output="b")),task)
    assert row["graph"]["nodes"][-1]["parameters"]=={"replay_training_prefix":True}
    assert row["resource_bindings"]==dict(training_reference="D5.F1",historical_simulation="D4.F1")
    assert row["automatic_connections"][0]["role"]=="same_upstream_prior"
    sources[3]["ecodata_resource_for"]="another-model"
    with pytest.raises(ValueError,match="historical_simulation"):
        field_workflow_option(dict(graph=dict(nodes=[left,bias],output="b")),task)


def test_automatic_history_from_scanned_files_reaches_desktop_export(tmp_path):
    from io import BytesIO
    import numpy as np
    import xarray as xr

    from ecodata.algorithms.platform_search import platform_registry
    from ecodata.desktop import field_workflows
    from ecodata.desktop.recommendations import make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner
    from ecodata.desktop.workflow_alternatives import include_training_resources
    from test_workflow_prior_graph_replay import cube

    if platform_registry().get("bias.xsdba_scaling").spec.status != "available":
        pytest.skip("Installed xsdba is needed for the numerical desktop export")
    datasets = {"app":cube("2025-01-01",[30.],[110.]),
                "prior":cube("2024-01-01",[30.],[110.],role="historical_simulation"),
                "observed":cube("2024-01-01",[30.],[110.],role="training_reference",
                                identity="independent-real-observation-fixture",amount=2.)}
    for stem, dataset in list(datasets.items()):
        ds = dataset.isel(lat=0,lon=0,drop=True).assign_attrs(entity_id="same-station")
        ds.temperature.attrs["spatial_semantics"]="point"
        datasets[stem]=ds
    expected=datasets["app"].temperature.values.copy()+2.
    datasets["app"].temperature.values[5]=np.nan
    datasets["prior"].temperature.values[11]=np.nan
    for stem, ds in datasets.items():
        ds.to_netcdf(tmp_path/f"{stem}.nc")
    scan,_=Scanner().scan(tmp_path)
    group={}
    approved={}
    for i,item in enumerate(scan["rows"],1):
        j,v=next((k,v) for k,v in enumerate(item["fields"],1) if v["name"]=="temperature")
        fid=f"D{i}.F{j}"
        group[item["name"]]=fid
        approved[fid]=dict(variable_name="temperature",header=v.get("original_header","temperature"))
    app=group["app.nc"]
    protocol=make_field_workflow_protocol(scan,{"fields":[app]}, {},approved)
    include_training_resources(scan,protocol,approved)
    # No manually specified resource ids or replay flag in the proposal.
    row=field_workflow_option(dict(graph=dict(nodes=[
        dict(id="a",algorithm="baseline.temporal_linear",parents=[app],parameters={}),
        dict(id="b",algorithm="bias.xsdba_scaling",parents=["a"],parameters={"adjustment_kind":"+"})],output="b")),
        dict(id="automatic",field_workflow_protocol=protocol))
    assert row["resource_bindings"]==dict(historical_simulation=group["prior.nc"],training_reference=group["observed.nc"])
    field_workflows.verify(scan,[row])
    assert row["field_trial_passed"],row["field_trials"]
    result=field_workflows.selected_result(scan,row)
    report=result["original_report"][0]
    assert report["resources"]["prior_graph_replay"]["operations"]==["baseline.temporal_linear"]
    assert report["automatic_connections"][0]["role"]=="same_upstream_prior"
    with xr.open_dataset(BytesIO(result["files"][0][1])) as actual:
        np.testing.assert_allclose(actual.temperature,expected,atol=1e-9)


from test_workflow_background_observations import declared_temperature_range


@pytest.mark.parametrize("use_csv",[False,True])
def test_automatic_background_fusion_from_scanned_sources_without_manual_second_parent(tmp_path,use_csv,declared_temperature_range):
    from ecodata.desktop.recommendations import make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner
    from test_workflow_background_observations import fixture, product
    import numpy as np

    _,example=fixture(tmp_path, csv=use_csv)
    scan,_=Scanner().scan(tmp_path)
    def lookup(name,variable):
        i,row=next((i,row) for i,row in enumerate(scan["rows"]) if row["name"]==name)
        j=next(j for j,f in enumerate(row["fields"],1) if f["name"]==variable)
        return f"D{i+1}.F{j}",i
    background,_=lookup("model.nc","temperature")
    observations,table_index=lookup("measurement.csv" if use_csv else "measurement.nc","value")
    protocol=make_field_workflow_protocol(scan,{"fields":[background,observations]},
        {"route":"station_grid","table_index":table_index}, {})
    example["graph"]["nodes"][0]["parents"]=[background]
    example["graph"]["nodes"][1]["parents"]=["a"]
    parsed=decode([dict(task="automatic-observations",graph=example["graph"])],
                  [dict(id="automatic-observations",field_workflow_protocol=protocol)])
    assert parsed["field_workflow_rejections"]==[]
    row,=parsed["field_workflows"]
    assert row["automatic_connections"]==[dict(node="b",role="measured_station_parent",field=observations)]
    out=product(scan,row)
    assert float(out.background_value[-1,-1])==305.
    assert np.isfinite(out.temperature).all()


def test_automatic_workflow_does_not_skip_history_replay_on_unverified_upstream():
    task,left=setup()
    left.update(algorithm="quality.robust_spike_mask",parameters={})
    bias=dict(id="b",algorithm="bias.xsdba_scaling",parents=["a"],parameters={})
    entry=dict(graph=dict(nodes=[left,bias],output="b"),
               resource_bindings=dict(training_reference="D5.F1",historical_simulation="D4.F1"))
    with pytest.raises(ValueError,match="未验证可重放"):
        field_workflow_option(entry,task)
    left.update(algorithm="units.harmonize",parameters={"target_unit":"K"})
    bias["parameters"]["replay_training_prefix"]=False
    with pytest.raises(ValueError,match="不能跳过"):
        field_workflow_option(entry,task)


def test_two_source_background_then_automatic_independent_station(tmp_path):
    from ecodata.desktop.recommendations import make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner
    from test_workflow_background_observations import fixture, product
    import numpy as np
    import xarray as xr

    fixture(tmp_path)
    with xr.open_dataset(tmp_path/"model.nc") as data:
        peer=data.load()
    # This second model branch is a separate source, never treated as observed.
    peer["temperature"].data=peer.temperature.values+2.
    peer.attrs["source_id"]="another-independent-grid"
    peer.to_netcdf(tmp_path/"another.nc")
    scan,_=Scanner().scan(tmp_path)
    def lookup(name,variable):
        i,row=next((i,row) for i,row in enumerate(scan["rows"]) if row["name"]==name)
        j=next(j for j,f in enumerate(row["fields"],1) if f["name"]==variable)
        return f"D{i+1}.F{j}"
    a=lookup("model.nc","temperature")
    o=lookup("measurement.nc","value")
    c=lookup("another.nc","temperature")
    protocol=make_field_workflow_protocol(scan,{"fields":[a,o,c]}, {}, {})
    proposed=dict(nodes=[dict(id="a",algorithm="fusion.primary_weighted_mean",parents=[a,c],
                             parameters={"primary_index":0,"primary_share":.75}),
                         dict(id="b",algorithm="fusion.residual",parents=["a"],parameters={})],output="b")
    row=field_workflow_option(dict(graph=proposed),dict(id="weighted-auto",field_workflow_protocol=protocol))
    assert row["automatic_connections"]==[dict(node="b",role="measured_station_parent",field=o)]
    out=product(scan,row)
    assert float(out.background_value[-1,-1])==pytest.approx(319.5)
    assert np.isfinite(out.temperature).all()
