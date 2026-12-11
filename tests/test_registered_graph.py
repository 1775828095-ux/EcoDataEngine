"""Functional graphs; synthetic values are not environmental accuracy evidence."""
from dataclasses import replace
import json
import numpy as np
import pytest

from ecodata.algorithms import platform_search as api
from ecodata.algorithms.registered_graph import discover, validate, execute_recommendation
from test_field_mutation import engine


def graph():
    return dict(nodes=[
        dict(id='clip',algorithm='constraint.series_nonnegative',parents=['source:0']),
        dict(id='fill',algorithm='fusion.series_missing_fallback',parents=['clip','source:1'])],
        output='fill')


def test_explicit_multibranch_graph_executes_real_parent_products(tmp_path):
    search=engine(tmp_path)
    try:
        search.states['s0'].precipitation.values[0]=-2
        search.context.sources[0].dataset.precipitation.values[0]=-2
        key=execute_recommendation(search,dict(graph=graph()))
        output=search.states[key].precipitation.values
        assert output[0]==0 and output[1]==2
        record=search.records[key]
        assert search.records[record['parents'][0]]['operation']=='constraint.series_nonnegative'
        assert record['parents'][1]=='s1'
        assert search.evaluated[key]['trace']
        assert search.registry.get('fusion.primary_weighted_mean').spec in search.available
    finally:search.close()


def test_recommended_node_tries_next_parameter_binding(tmp_path, monkeypatch):
    from ecodata.algorithms.raster_gap_prediction import DeclaredRangeProjection

    search = engine(tmp_path)
    operation = DeclaredRangeProjection()
    search.registry.register(operation)
    search.context.parameters['target_valid_range'] = [0, 1]
    monkeypatch.setattr(search, "options", lambda spec, parents: iter([
        {"target_valid_range": [5, 0]}, {"target_valid_range": [0, 1]},
    ]))
    try:
        proposed = {"nodes": [{"id": "clip", "algorithm": operation.spec.id, "parents": ["source:1"]}],
                    "output": "clip"}
        result = execute_recommendation(search, {"graph": proposed})
        np.testing.assert_array_equal(search.states[result].precipitation.values, 1)
        assert search.records[result]["parameters"] == {"target_valid_range": [0, 1]}
    finally:
        search.close()


def test_mutation_bridges_actual_parents_before_fusion(tmp_path):
    from ecodata.algorithms.bridges import UnitHarmonizeBridge

    search = engine(tmp_path)
    try:
        search.registry.register(UnitHarmonizeBridge())
        support = search.states['s1'].precipitation
        support.values[:] = .2
        support.attrs['units'] = 'cm/day'
        spec = search.registry.get('fusion.series_missing_fallback').spec
        candidate = search.candidate(None, None, spec, search.roots, {'primary_index': 0}, 'insert_node')
        assert candidate['adaptation'] == {'planner': 'APE', 'steps': ['units.harmonize']}
        result = search.execute(candidate['child'], 'mutation')
        assert result['status'] == 'ELIGIBLE_OUTPUT'
        upstream = search.records[candidate['child']]['parents'][1]
        assert search.records[upstream]['parents'] == ['s1']
        np.testing.assert_allclose(search.states[candidate['child']].precipitation.values.ravel(), [1, 2, 3, 5, 2])
        assert support.attrs['units'] == 'cm/day'
    finally:
        search.close()


def test_mutation_derives_parameter_domain_after_exact_time_bridge(tmp_path):
    import xarray as xr
    from ecodata.algorithms.bridges import ExactTimeWindowBridge
    from ecodata.algorithms.composition_decision import PrimaryWeightedMean
    from ecodata.algorithms.field_mutation import GraphMutation
    from ecodata.algorithms.registry import AlgorithmRegistry
    from test_field_mutation import model
    from test_series_fusion import context, data

    primary = data([1, 2, 3, 4, 5])
    support = data([5, 6, 7, 8, 9, 10], source='support')
    registry = AlgorithmRegistry()
    plugin = PrimaryWeightedMean()
    registry.register(plugin)
    registry.register(ExactTimeWindowBridge())
    search = GraphMutation(context(primary, support), registry, dict(soft_guidance=False), model(),
                           primary.precipitation.copy(), tmp_path,
                           dict(objective_limit=20, proposal_limit=100, wall_seconds=60), 7)
    try:
        assert not search.options(plugin.spec, search.roots)
        parents, params = next(search.option_bindings(plugin.spec, search.roots))
        assert search.records[parents[1]]['operation'] == 'bridge.select_time'
        proposal = search.candidate(None, None, plugin.spec, parents, params, 'insert_node')
        result = search.execute(proposal['child'], 'mutation')
        assert result['status'] == 'ELIGIBLE_OUTPUT'
        assert params['primary_index'] == 0
        expected = params['primary_share'] * primary.precipitation + (1-params['primary_share']) * support.precipitation
        xr.testing.assert_allclose(search.states[proposal['child']].precipitation, expected)
    finally:
        search.close()


def test_legacy_recipe_preserves_requested_steps_even_with_an_identity_output(tmp_path):
    search = engine(tmp_path)
    try:
        search.states['s1'].precipitation.values[0] = -2
        search.request['recommended_recipes'] = [dict(
            scope={'variable': 'precipitation'}, steps=['constraint.series_nonnegative'] * 2)]
        search.initialize_recommendations()
        receipt, = search.recommendation_receipts
        assert receipt['status'] == 'PASS'
        assert [trial['root'] for trial in receipt['trials']] == search.roots
        rejected, accepted = receipt['trials']
        assert rejected['status'] == 'REJECTED' and 'fixed reference support' in rejected['error']
        key, = receipt['keys']
        records = accepted['executed_graph']['records']
        first, = records[key]['parents']
        assert records[first]['parents'] == ['s1']
        assert records[first]['operation'] == records[key]['operation'] == 'constraint.series_nonnegative'
        assert search.states[key].precipitation.values.ravel()[0] == 0
    finally:
        search.close()


def test_recommended_graph_records_and_executes_an_automatic_unit_adapter(tmp_path):
    from ecodata.algorithms.bridges import UnitHarmonizeBridge

    search = engine(tmp_path)
    try:
        search.registry.register(UnitHarmonizeBridge())
        background = search.context.sources[1].dataset
        background.precipitation.values[:] = .2
        background.precipitation.attrs["units"] = "cm/day"
        proposed = dict(graph=dict(nodes=[dict(
            id="fill", algorithm="fusion.series_missing_fallback", parents=["source:0", "source:1"],
            parameters={"primary_index": 0})], output="fill"))
        key = execute_recommendation(search, proposed)
        node = search.records[key]
        assert proposed["adaptation"] == [{"node": "fill", "planner": "APE", "planned_candidates": 1}]
        bridge = search.records[node["parents"][1]]
        assert bridge["operation"] == "units.harmonize"
        assert bridge["parents"] == ["s1"]
        assert search.evaluated[key]["status"] == "ELIGIBLE_OUTPUT"
        np.testing.assert_allclose(search.states[key].precipitation.values.ravel(), [1., 2., 3., 5., 2.])
    finally:
        search.close()


@pytest.mark.parametrize('change',[
    lambda g:g['nodes'][0].update(parents=['fill']),
    lambda g:g['nodes'][0].update(parameters={'fitted_state':'forged'}),
    lambda g:g.update(output='clip'),
    lambda g:g['nodes'][0].update(algorithm='invented'),
])
def test_invalid_graph_cannot_bypass_contracts(tmp_path,change):
    search=engine(tmp_path)
    try:
        proposed=graph();change(proposed)
        with pytest.raises((ValueError,KeyError)):validate(proposed,search.registry,2)
        assert search.executor.calls==0
    finally:search.close()


def test_discovery_inspects_every_algorithm_without_labels_or_execution(tmp_path):
    search=engine(tmp_path)
    try:
        original=discover(search.registry,search.context,max_bindings=1)
        altered=replace(search.context,validation_reference=search.reference*100)
        assert discover(search.registry,altered,max_bindings=1)==original
        assert {r['id'] for r in original['algorithms']}=={s.id for s in search.registry.specs()}
        assert search.executor.calls==0
        assert json.loads((tmp_path/'registry_discovery.json').read_text())['complete_registry_scan']
    finally:search.close()


def test_neural_discovery_keeps_validation_role_without_reference_values(monkeypatch):
    import pandas as pd
    import xarray as xr

    from ecodata.algorithms import plugins
    from ecodata.algorithms.contracts import AlgorithmContext
    from ecodata.algorithms.registered_graph import execute_field_graph, proposal_request
    from ecodata.algorithms.registry import AlgorithmRegistry
    from ecodata.algorithms.series_fusion import SeriesNonnegative
    from ecodata.core.schemas import EcoDataBundle
    from ecodata.fusion import neural_reconstruction

    monkeypatch.setattr(plugins, "find_spec", lambda name: None if name == "focal_frequency_loss" else object())
    assert plugins.NeuralReconstructionPlugin("fno").spec.status == "available"
    assert plugins.NeuralReconstructionPlugin("multiscale_uno").spec.status == "dependency_missing"
    assert plugins.NeuralReconstructionPlugin("observation_guided_uno").spec.status == "dependency_missing"

    # Exercise the compatibility contracts without loading the training backends.
    monkeypatch.setattr(plugins, "find_spec", lambda name: object())
    registry = AlgorithmRegistry()
    for backend in ("fno", "multiscale_uno", "observation_guided_uno"):
        registry.register(plugins.NeuralReconstructionPlugin(backend))
    data = xr.Dataset(
        {"precipitation": (("time", "lat", "lon"), np.ones((3, 2, 2)),
                           {"units": "mm", "data_kind": "continuous",
                            "spatial_semantics": "grid_estimate", "temporal_semantics": "instantaneous"})},
        coords={"time": pd.date_range("2024-01-01", periods=3), "lat": [40., 41.], "lon": [-101., -100.]},
        attrs={"crs": "EPSG:4326"},
    )
    observations = pd.DataFrame({"station_id": ["A", "B"], "longitude": [-101., -100.],
                                 "latitude": [40., 41.], "value": [1., 2.], "unit": ["mm", "mm"],
                                 "split": ["train", "validation"]})
    context = AlgorithmContext(
        (EcoDataBundle(data),), "precipitation", "continuous", observations=observations,
        validation_reference=data.precipitation * 100, validation_role="validation",
    )
    request = {"task": "spatial", "unit": "mm", "allow_training": True}
    payload = proposal_request(registry, context, request)
    assert payload["discovery"] == discover(registry, context)
    assert payload["discovery"] == discover(registry, replace(context, validation_reference=None))
    assert payload == proposal_request(registry, replace(context, validation_reference=None), request)
    assert not payload["reference_used"]
    assert all(row["root_eligible"] for row in payload["discovery"]["algorithms"])
    assert all(row["eligible"] for row in payload["requirements"]["matches"].values())

    for role in (None, "final_test"):
        rejected = proposal_request(registry, replace(context, validation_role=role), request)
        assert not any(row["root_eligible"] for row in rejected["discovery"]["algorithms"])
        assert not any(row["eligible"] for row in rejected["requirements"]["matches"].values())

    point = EcoDataBundle(data.isel(lat=[0], lon=[0]))
    assert not any(row["root_eligible"] for row in discover(registry, replace(context, sources=(point,)))["algorithms"])

    def run(background, stations, *, auxiliaries, config):
        assert list(background.data_vars) == ["precipitation"]
        assert set(stations["split"]) == {"train", "validation"}
        assert config.backend == "fno"
        output = background.copy(deep=True)
        output.precipitation.values[...] -= 2
        return neural_reconstruction.NeuralReconstructionResult(output, {}, pd.DataFrame(), ())

    monkeypatch.setattr(neural_reconstruction, "run_neural_reconstruction", run)
    source = xr.merge([data.precipitation.rename("unrelated").to_dataset(), data])
    context = replace(context, sources=(EcoDataBundle(source),), model_constraints={"nonnegative": True})
    registry.register(SeriesNonnegative())
    graph = {"nodes": [
        {"id": "reconstruct", "algorithm": "neural.fno", "parents": ["source:0"]},
        {"id": "clip", "algorithm": "constraint.series_nonnegative", "parents": ["reconstruct"]},
    ], "output": "clip"}
    output, _ = execute_field_graph(graph, registry, context)
    np.testing.assert_array_equal(output.precipitation.values, 0)
    with pytest.raises(ValueError, match="Actual parent contract"):
        execute_field_graph(graph, registry, replace(context, validation_role="final_test"))


def test_public_request_carries_explicit_graph_without_fixed_recipe():
    req=dict(variable='precipitation')
    row=dict(id='generated',task='task',graph=graph(),scope=dict(variable='precipitation'))
    result=api.with_recommendations(req,[row])
    assert result['recommended_graphs'][0]['graph']==graph()
    assert 'recommended_recipes' not in result


def test_paired_station_graph_accepts_unit_bridge_with_one_parent():
    from ecodata.desktop.recommendations import paired_station_graph_components, validate_graph_option

    components = paired_station_graph_components(nonnegative=True)
    protocol = {"source_count": 1, "variable": "precipitation", "components": components}
    graph = {"nodes": [
        {"id": "to_cm", "algorithm": "units.harmonize", "parents": ["source:0"],
         "parameters": {"target_unit": "cm"}},
        {"id": "to_mm", "algorithm": "units.harmonize", "parents": ["to_cm"],
         "parameters": {"target_unit": "mm"}},
    ], "output": "to_mm"}
    option = validate_graph_option({"graph": graph}, protocol)
    assert option["graph"] == graph
    assert "fusion.residual" not in components


def test_no_processing_needed_is_a_valid_proposal(tmp_path):
    search=engine(tmp_path)
    try:
        search.execute('s1','source_baseline')
        assert execute_recommendation(search,dict(graph=dict(nodes=[],output='source:1')))=='s1'
    finally:search.close()


def test_spatial_registry_kernel_uses_only_actual_observation_parent(tmp_path):
    from test_recommendation_search import engine as spatial_engine
    search=spatial_engine(tmp_path,['spatial.blend'])
    operation='station.pykrige_ordinary'
    assert operation in search.registry_operations
    key=next(k for k in search.leaves if search.records[k]['operation']==operation)
    assert search.records[search.records[key]['parents'][0]]['operation']=='spatial.observations'
    executor=search.executors[0]
    baseline=executor.run(search.nodes(key),key)['outputs']['field'].value.copy()
    cohort=dict(search.folds[0]['cohort']);cohort['y']=cohort['y']+3
    changed=search.executor(cohort,'functional_test').run(search.nodes(key),key)['outputs']['field'].value
    np.testing.assert_allclose(changed-baseline,3,atol=1e-5)
    assert len(search.registry.specs())>len(search.registry_operations)


def test_spatial_explicit_graph_can_use_previously_unbound_registered_algorithm(tmp_path):
    from test_recommendation_search import engine as spatial_engine
    search=spatial_engine(tmp_path,['spatial.blend'])
    search.request['recommended_recipes']=[]
    search.request['recommended_graphs']=[dict(scope=dict(variable='temperature'),graph=dict(nodes=[
        dict(id='estimate',algorithm='station.pykrige_ordinary',parents=['observations']),
        dict(id='combine',algorithm='spatial.blend',parents=['estimate','source:0'],parameters=dict(weight=.5))],output='combine'))]
    search.validate_recommendations()
    receipt=search.recommendation_receipts[0]
    assert receipt['status']=='PASS',receipt
    sink=search.records[receipt['keys'][0]]
    assert search.records[sink['parents'][0]]['operation']=='station.pykrige_ordinary'
    assert search.rows[0]['traces']


def test_page_uses_public_recommendation_and_search_service(tmp_path,monkeypatch):
    from ecodata.interface.search_page import process_search_upload
    calls=[]
    provider=lambda payload:None
    monkeypatch.setattr(api,'recommend_and_submit',lambda *a,**kw:calls.append(kw) or dict(status='CHECK'))
    assert process_search_upload([],{},None,tmp_path,recommendation_provider=provider)['status']=='CHECK'
    assert calls[0]['provider'] is provider


def test_desktop_graph_is_search_admission_not_false_numerical_release():
    from ecodata.desktop.release_gate import selectable,allowed
    row=dict(graph=graph(),execution_release=dict(status='search_only'),
        search_admission=dict(protocol='registered-graph-search-v1',status='SEARCH_ONLY',route='station_grid'))
    assert selectable(row) and not allowed(row)


def test_last_legal_proposal_is_measured_without_exceeding_proposal_budget(tmp_path):
    search=engine(tmp_path)
    try:
        search.execute('s1','source_baseline')
        before=search.executor.calls
        def neighbourhood(sink,family,destruction):
            spec=search.registry.get('fusion.series_missing_fallback').spec
            row=search.candidate(sink,None,spec,['s0','s1'],dict(primary_index=0),'budget_boundary')
            search.attempts=search.budget['proposal_limit']
            yield row
        search.neighbourhood=neighbourhood
        child=search.propose('s1','structure','random',search.rng)
        assert child and search.executor.calls>before
        assert search.attempts==search.budget['proposal_limit']
        assert search.transitions[-1]['actual_execution']
    finally:search.close()


def test_every_spatial_registry_leaf_has_mutation_opportunity(tmp_path):
    from test_recommendation_search import engine as spatial_engine
    search=spatial_engine(tmp_path,['spatial.blend'])
    rng=np.random.default_rng(31)
    seen={search.records[search.candidate(search.leaves[0],'algorithm',rng)]['operation'] for _ in range(400)}
    assert set(search.registry_operations)<=seen


def test_target_geometry_and_missingness_reach_common_rule_consumer(tmp_path):
    from ecodata.algorithms.registered_graph import proposal_request
    search=engine(tmp_path)
    try:
        payload=proposal_request(search.registry,search.context,
            dict(task='temporal',target_times=[str(t) for t in search.states['s0'].time.values]))
        required=payload['requirements']['requirements']['required']
        assert 'temporal_missing_recovery' in required
        assert payload['target']['times']
        assert not payload['reference_used']
    finally:search.close()


def test_desktop_accepts_generated_graph_outside_legacy_recipes():
    from ecodata.desktop.recommendations import validate as admit,shared_algorithm_catalogue
    from ecodata.algorithms.spatial_fusion_task import graph_components
    registry=api.platform_registry()
    task=dict(id='C1:fusion',operation='fusion',allowed_recipes=[],context=dict(pair_details=[]),
        graph_protocol=dict(source_count=2,variable='temperature',components=graph_components(registry),resources=['observations']))
    proposed=dict(nodes=[dict(id='estimate',algorithm='station.pykrige_ordinary',parents=['observations']),
        dict(id='blend',algorithm='spatial.blend',parents=['estimate','source:0'])],output='blend')
    rows=admit(dict(recommendations=[dict(task=task['id'],recipe='generated_graph',graph=proposed,reason='contract proposal')]),
        dict(tasks=[task],shared_algorithm_catalogue=shared_algorithm_catalogue()))
    assert rows[0]['graph']['nodes'][0]['algorithm']=='station.pykrige_ordinary'
    assert rows[0]['scope']['variable']=='temperature' and not rows[0].get('advisory_only')


def test_resources_are_actual_edges_and_never_validation_labels(tmp_path):
    from ecodata.algorithms.autonomous_decision import Executor
    search=engine(tmp_path)
    try:
        aux=search.context.sources[1].dataset.copy(deep=True)
        context=replace(search.context,auxiliaries=(aux,),validation_reference=search.reference)
        executor=Executor(context,search.registry)
        key=search.intern('fusion.series_missing_fallback',['s0','s1'],dict(primary_index=0))
        _,trace=executor.execute(search.records,key)
        node=next(row for row in trace if row['operation']=='fusion.series_missing_fallback')
        assert any(edge['to'].endswith('.resource_auxiliaries') for edge in node['edges'])
        assert all('validation' not in row['operation'] for row in trace)
        assert 'validation_reference' not in executor.context_resources
    finally:search.close()
