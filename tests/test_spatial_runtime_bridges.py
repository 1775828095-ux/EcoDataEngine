import numpy as np
import pandas as pd
import pytest

from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.spatial_fusion_task import SpatialGraph, SpatialSearch


def cohort_and_graph():
    xy = np.array([[1., 3.], [2., 3.], [1., 4.], [2., 4.]])
    cohort = dict(query_count=4, allxy=xy, sxy=np.empty((0, 2)),
                  times=pd.date_range('2020-03-01', periods=3), sources=[np.arange(12.).reshape(3,4)],
                  target_lat=(3., 4.), target_lon=(1., 2.), aux=[])
    graph = dict(nodes=[dict(id='positive', algorithm='constraint.series_nonnegative', parents=['source:0']),
                        dict(id='resample', algorithm='spatial.bilinear', parents=['positive']),
                        dict(id='sample', algorithm='bridge.grid_to_points', parents=['resample'])], output='sample')
    return cohort, graph


def runtime():
    return SpatialGraph(dict(variable='temperature', physical_variable='air_temperature', unit='K',
                             temporal_semantics='instantaneous', nonnegative=True),
                        dict(objective_limit=64, wall_seconds=60))


def bind(engine, graph):
    src = engine.intern('spatial.source', [], dict(index=0))
    components, resources = engine.recommendation_ports(0)
    return engine.bind_recommendation(graph, [src], components, resources)


def test_spatial_trials_preserve_real_grid_and_replay_measured_point_bridge(monkeypatch):
    cohort, graph = cohort_and_graph()
    engine = runtime()
    key = bind(engine, graph)
    run = engine.executor(cohort, 'sample_review').run(engine.nodes(key), key)
    np.testing.assert_allclose(run['outputs']['field'].value, cohort['sources'][0])
    step = next(row for row in run['trace'] if row['operation'] == 'spatial.bilinear')
    metadata = step['outputs']['dataset']['metadata']
    assert [node['algorithm'] for node in metadata['resolved_field_graph']['nodes']] == ['bridge.points_to_grid', 'spatial.bilinear']
    assert metadata['registry_trace'][-1]['connection']['planner'] == 'APE'
    assert run['intermediates'][step['node']]['dataset'].value.temperature.dims == ('time','lat','lon')
    assert [event['algorithm'] for event in engine.account.events] == [
        'spatial.source','constraint.series_nonnegative','bridge.points_to_grid','spatial.bilinear','bridge.grid_to_points']
    frozen = dict(key=key, records=engine.records)
    replay = runtime()
    replay_key = SpatialSearch.bind_graph(replay, frozen)
    from ecodata.algorithms import ape_capabilities

    def forbidden(*args, **kwargs):
        pytest.fail('A frozen spatial deployment must execute the measured graph')

    monkeypatch.setattr(ape_capabilities, 'plan_connection', forbidden)
    replay.account.begin_deployment()
    executed = replay.executor(cohort,'deploy').run(replay.nodes(replay_key), replay_key)
    np.testing.assert_allclose(executed['outputs']['field'].value, cohort['sources'][0])


def test_spatial_trial_rejects_missing_target_grid_without_inventing_one():
    cohort, graph = cohort_and_graph()
    del cohort['target_lat'], cohort['target_lon']
    engine = runtime()
    key = bind(engine, graph)
    with pytest.raises(DAGError) as err:
        engine.executor(cohort, 'sample_review').run(engine.nodes(key), key)
    assert err.value.trace[-1]['operation'] == 'spatial.bilinear'
    assert 'connection_attempts' in err.value.details


def test_paired_scorer_uses_registered_sampling_bridge_for_grid_sink():
    cohort, graph = cohort_and_graph()
    graph['nodes'].pop()
    graph['output'] = 'resample'
    engine = runtime()
    key = bind(engine, graph)
    run = engine.executor(cohort, 'sample_review').run(engine.nodes(key), key)
    field = run['outputs']['field']
    np.testing.assert_allclose(field.value, cohort['sources'][0])
    boundary = field.metadata['resolved_paired_graph']
    assert [node['algorithm'] for node in boundary['nodes']] == ['bridge.grid_to_points']
    assert engine.records[key]['resolved_paired_graph'] == boundary


def test_shared_budget_stops_after_real_bridge_and_preserves_deployment_calls():
    from ecodata.algorithms.search_accounting import SearchAccount

    cohort, graph = cohort_and_graph()
    engine = runtime()
    engine.account = SearchAccount(64, 60, total_calls=5)
    engine.account.protect_deployment(2, 1)
    engine.account.configure_deployment(2, 10)
    key = bind(engine, graph)
    with pytest.raises(DAGError) as err:
        engine.executor(cohort, 'search').run(engine.nodes(key), key)
    assert err.value.details['budget_exhausted']
    assert [event['algorithm'] for event in engine.account.events] == [
        'spatial.source','constraint.series_nonnegative','bridge.points_to_grid']
    assert engine.account.exhausted('search') and not engine.account.exhausted('deploy')


def test_mutation_can_draw_and_score_bridge_candidate_outside_direct_seeds(tmp_path):
    from ecodata.algorithms import platform_search as api
    from ecodata.algorithms.spatial_fusion_task import SpatialTask
    from test_spatial_relationship_fusion import fixture, BUDGET

    items, request, _ = fixture()
    request.update(target_lat=[30., 30.5, 31.], target_lon=[110., 110.5, 111.])
    parsed, audit = api.parse_inputs(items)
    engine = SpatialSearch(SpatialTask.build(parsed, request, audit), tmp_path, BUDGET, 42)
    assert 'spatial.bilinear' not in engine.compatible_field_operations
    assert 'spatial.bilinear' in engine.bridge_field_candidates
    parent = engine.leaves[0]

    class DrawBridge:
        def choice(self, options):
            return next(item for item in ('registered_bridge_candidate','spatial.bilinear',parent) if item in options)

    key = engine.candidate(parent, 'add', DrawBridge())
    assert engine.records[key]['operation'] == 'spatial.bilinear'
    engine.execute(key, 'mutation')
    assert engine.rows[-1]['status'] == 'PASS', engine.rows[-1]
    assert engine.rows[-1]['bridge_field_candidates'] == ['spatial.bilinear']
    assert engine.rows[-1]['metrics']['RMSE'] >= 0
    assert engine.records[key]['resolved_field_graph']['nodes'][0]['algorithm'] == 'bridge.points_to_grid'
    assert engine.records[key]['resolved_paired_graph']['nodes'][0]['algorithm'] == 'bridge.grid_to_points'
