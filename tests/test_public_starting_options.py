"""Functional inputs only; no environmental accuracy claim."""
import json
import pytest
from ecodata.algorithms import platform_search as api
from ecodata.algorithms.spatial_selection_protocol import split_locations
from test_spatial_relationship_fusion import fixture

BUDGET=dict(objective_limit=32,total_call_limit=400,proposal_limit=40,wall_seconds=45)


def declared():
    inputs,request,obs=fixture()
    obs.loc[obs.station_id=='e','split']='test'
    inputs[0]=api.SearchInput('obs.csv','observations',obs.to_csv(index=False).encode())
    request.update(spatial_validation=dict(training_ids=list('abc'),development_ids=['d'],
        block_by_station=dict(a=0,b=1,c=2,d=3)),registry_expansion=False)
    return inputs,request,obs


def test_explicit_spatial_partition_rejects_overlap_and_missing_locations():
    _,_,obs=declared();meta=obs[obs.station_id!='e'].drop_duplicates('station_id')
    valid=dict(training_ids=list('abc'),development_ids=['d'],block_by_station=dict(a=0,b=1,c=2,d=3))
    assert split_locations(meta,42,declaration=valid)['folds']==[(list('abc'),['d'])]
    with pytest.raises(ValueError,match='overlap'):
        split_locations(meta,42,declaration=dict(valid,block_by_station=dict(a=0,b=1,c=2,d=0)))
    with pytest.raises(ValueError,match='disjoint'):
        split_locations(meta,42,declaration=dict(valid,development_ids=['c']))


def test_explicit_reference_order_binds_coordinates_by_station_identity(tmp_path):
    from ecodata.algorithms.spatial_fusion_task import SpatialTask,SpatialSearch
    inputs,request,obs=fixture()
    request['spatial_validation']=dict(training_ids=list('abc'),development_ids=['e','d'],
        block_by_station=dict(a=0,b=1,c=2,d=3,e=4))
    parsed,audit=api.parse_inputs(inputs)
    engine=SpatialSearch(SpatialTask.build(parsed,request,audit),tmp_path,BUDGET,42)
    meta=obs.drop_duplicates('station_id').set_index('station_id')
    import numpy as np
    np.testing.assert_array_equal(engine.folds[0]['query'],meta.loc[['e','d'],['longitude','latitude']])
    key=next(k for k in engine.leaves if engine.records[k]['operation']=='spatial.source')
    engine.execute(key)
    assert engine.rows[0]['metrics']['RMSE']==pytest.approx(1.)


def test_registry_binding_passes_only_real_paired_queries_to_upstream_kernel():
    from ecodata.algorithms.spatial_registry_binding import execute
    from ecodata.algorithms.open_source_stations import MetPyStationPlugin
    import numpy as np
    sxy=np.array([[110,30],[111,30],[110,31],[111,31]],float)
    xy=np.array([[110.2,30.2],[110.7,30.6],[110.3,30.8]],float)
    cohort=dict(allxy=xy,sxy=sxy)
    output,report=execute(MetPyStationPlugin('linear'),np.array([[1.,2.,3.,4.]]),cohort,
        dict(variable='temperature',unit='K'))
    assert output.shape==(1,3) and np.isfinite(output).all()
    assert report['frame_calls']==1 and report['reference_used'] is False


@pytest.mark.parametrize('isolate',[False,True])
def test_registered_idw_keeps_paired_shape_and_timeout_is_explicit(isolate):
    from ecodata.algorithms.spatial_registry_binding import execute
    from ecodata.algorithms.plugins import IDWPlugin
    from ecodata.core.temporary import scratch_root
    import numpy as np
    cohort=dict(sxy=np.array([[110,30],[111,30],[110,31],[111,31]],float),
        allxy=np.array([[110.2,30.2],[110.7,30.6],[110.3,30.8]],float))
    values=np.array([[1.,2.,3.,4.]])
    request=dict(variable='temperature',unit='K')
    result,_=execute(IDWPlugin(),values,cohort,request,timeout=15 if isolate else None)
    assert result.shape==(1,3) and np.isfinite(result).all()
    if isolate:
        before=set(scratch_root().glob('ecodata-station-call-*'))
        with pytest.raises(ValueError,match='deadline; worker stopped'):
            execute(IDWPlugin(),values,cohort,request,timeout=.001)
        assert set(scratch_root().glob('ecodata-station-call-*'))==before


def test_proposals_use_real_development_scores_but_not_final_labels(tmp_path, monkeypatch):
    # Hold the outbound mask constant so only the sealed labels change between runs.
    monkeypatch.setattr("ecodata.core.outbound_samples.randbelow", lambda n: n // 2)
    inputs,request,obs=declared();payloads=[]
    def provider(payload):
        payloads.append(payload)
        return dict(graph=dict(nodes=[dict(id='fit',algorithm='spatial.affine',parents=['source:0','observations'],parameters={})],output='fit'),reason='Retained-pair bias')
    first=api.prepare_search_options(inputs,request,tmp_path/'a',provider=provider,budget=BUDGET)
    obs.loc[obs.station_id=='e','value']+=20
    inputs[0]=api.SearchInput('obs.csv','observations',obs.to_csv(index=False).encode())
    second=api.prepare_search_options(inputs,request,tmp_path/'b',provider=provider,budget=BUDGET)
    assert payloads[0]==payloads[1]
    assert first['options']==second['options']
    assert any(o['origin']=='DeepSeek' for o in first['options'])
    assert all(o['metrics']['count']>0 for o in first['options'])
    assert first['location_protocol']['folds']==[(list('abc'),['d'])]


def test_frozen_start_is_consumed_by_real_mutation_and_candidate_export(tmp_path):
    inputs,request,_=declared()
    options=api.prepare_search_options(inputs,request,tmp_path/'options',budget=BUDGET)['options']
    selected=next(o for o in options if o['graph']['nodes'])
    request.update(recommendations_frozen=True,recommended_graphs=[dict(id=selected['id'],graph=selected['graph'],scope=dict(variable='temperature'))])
    from ecodata.algorithms.registered_graph import recommendation_session
    def unexpected(_):raise AssertionError('A selected starting graph must not be replaced by another DS call')
    with recommendation_session(unexpected):
        result=api.submit_search(inputs,request,None,tmp_path/'search',budget=BUDGET,seed=42)
    assert result['optimizer']['shared_driver'].endswith('random_graph_search')
    assert result['recommendation_validation'][0]['status']=='PASS'
    transitions=json.loads((tmp_path/'search/transitions.json').read_text())
    seed_key=result['recommendation_validation'][0]['keys'][0]
    assert any(t['parent']==seed_key for t in transitions)
    # A parameter child may already be an initial comparator: that is a cache
    # hit, not a new execution. The same bounded run must also execute new edits.
    assert any(t['actual_execution'] for t in transitions)
    assert result['post_selection_assessment']['used_for_selection'] is False
    assert result['post_selection_assessment']['conditioning_station_ids']==list('abc')
    from ecodata.desktop.result_summary import ranked_candidates,candidate_options,export_evaluated_candidate
    rows=ranked_candidates(tmp_path/'search',result)
    display=dict(grid_searches=dict(task=dict(search_folder=str(tmp_path/'search'),rankings=rows,evidence={})))
    choices=candidate_options(display)
    assert any(c['phase']=='mutation' for c in choices)
    chosen=next(c for c in choices if c['phase']=='mutation')
    export_evaluated_candidate(tmp_path/'search',chosen['key'],tmp_path/'alternative.zip')
    assert (tmp_path/'alternative.zip').is_file()


def test_starting_options_feed_actual_covariate_trial_back_to_model(tmp_path):
    inputs, request, _ = fixture(aux=True)
    request['registry_expansion'] = False
    calls = []

    def provider(payload):
        calls.append(payload)
        assert payload['evidence_tools']['auxiliaries']['aux:0']['unit'] == 'm'
        if len(calls) == 1:
            return dict(action='inspect', checks=[dict(id='residual_relation', sources=['source:0', 'observations'])])
        if len(calls) == 2:
            assert payload['evidence_results'][0]['variables']['aux:0']['count'] > 0
            node = dict(id='fit', algorithm='spatial.aux_affine', parents=['aux:0', 'observations'])
            return dict(action='propose', graph=dict(nodes=[node], output='fit'))
        trial, = payload['development_trials']
        assert trial['status'] == 'PASS' and trial['metrics']['count'] > 0
        return dict(action='stop')

    summary = api.prepare_search_options(inputs, request, tmp_path / 'options', budget=BUDGET, provider=provider)
    assert len(calls) == 3
    chosen = next(option for option in summary['options'] if option['origin'] == 'DeepSeek')
    assert chosen['graph']['nodes'][0]['parents'] == ['aux:0', 'observations']
    assert summary['fusion_agent_audit']['stop_reason'] == 'MODEL_STOPPED'


def test_desktop_starting_choice_is_not_ignored(tmp_path,monkeypatch):
    import os
    os.environ['QT_QPA_PLATFORM']='offscreen'
    from PySide6.QtWidgets import QApplication
    from ecodata.desktop.__main__ import Window
    from ecodata.desktop import wrf_station_gap
    from ecodata.desktop.scan import inventory
    app=QApplication.instance() or QApplication([])
    window=Window();path=tmp_path/'input';path.write_bytes(b'functional-test')
    window.scan=dict(path=path,signature=tuple(inventory(path)),research_tasks=dict(wrf=[dict(tool='wrf_station_gap',request={})]))
    window.decision_model='wrf'
    option=dict(id='start',graph=dict(nodes=[],output='source:0'),metrics=dict(RMSE=2.,MAE=1.),origin='platform_comparator',reason='Test input')
    value=dict(options=[option],request=dict(variable='temperature'),inventory=dict(input_sha256=['g','s']))
    monkeypatch.setattr(wrf_station_gap,'prepare',lambda *a,**k:value)
    monkeypatch.setattr(window,'work',lambda fn,callback:callback(fn(lambda _:None)))
    taken=[];monkeypatch.setattr(window,'run_wrf_public_search',lambda rows:taken.extend(rows))
    window.prepare_wrf_public_search()
    assert window.recommendation_checks[0].isEnabled()
    window.recommendation_checks[0].setChecked(True)
    window.continue_recommendations()
    assert taken[0]['graph']==option['graph'] and taken[0]['id']=='start'
    window.batch_timer.stop();window.close();app.processEvents()
