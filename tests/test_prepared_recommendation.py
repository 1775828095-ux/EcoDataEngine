"""Functional transport/contract checks; synthetic fixtures are not accuracy evidence."""
import json
import pytest
from ecodata.algorithms import platform_search as api
from ecodata.algorithms.registered_graph import recommendation_session,has_recommender


@pytest.mark.parametrize('stage', ['recommendation', 'station_proposal'])
def test_recommendation_context_budget_trims_samples_and_keeps_metadata(monkeypatch, stage):
    from copy import deepcopy
    from ecodata.desktop import service

    field_ids = ['D1.F1', 'D2.F1']
    summary = dict(stage=stage, shared_algorithm_catalogue={'spatial.blend': {'name': '加权融合'}},
                   engineering_documents=[{'id': 'E1', 'text': '降水累计'}],
                   tasks=[dict(context=dict(pair_details=[dict(id=fid, header='降水', unit='mm/day',
                              perturbed_samples=list(range(48))) for fid in field_ids]),
                              pretrial_evidence=dict(source_sample_counts=dict.fromkeys(field_ids, 48)))])
    # The payload budget still has to trim paired retained rows after summarization.
    summary['retained_samples'] = [dict(sample=i,values={'source':i}) for i in range(48)]
    expected = deepcopy(summary)
    expected['retained_samples'] = expected['retained_samples'][:6]
    reference = service.preview(expected)
    reserved = json.loads(reference.body)['max_tokens'] + service.DEEPSEEK_CHAT_OVERHEAD
    monkeypatch.setattr(service, 'DEEPSEEK_CONTEXT_LIMIT', len(reference.body) + reserved)
    approved = service.preview(summary)
    envelope = json.loads(approved.body)
    assert envelope['messages'][0]['content'] == json.loads(reference.body)['messages'][0]['content']
    expected_payload = json.loads(json.loads(reference.body)['messages'][1]['content'])
    assert json.loads(envelope['messages'][1]['content']) == json.loads(approved.summary) == expected_payload
    assert len(approved.body) + reserved <= service.DEEPSEEK_CONTEXT_LIMIT
    assert summary['tasks'][0]['pretrial_evidence']['source_sample_counts'] == dict.fromkeys(field_ids, 48)


def test_initial_recommendation_uses_48_permitted_grid_samples_in_actual_messages(tmp_path):
    import numpy as np
    import pandas as pd
    import xarray as xr
    from ecodata.desktop import recommendations, service

    path = tmp_path / 'rain.nc'
    values = np.arange(800.).reshape(8, 10, 10)
    xr.Dataset({'rain': (('time', 'lat', 'lon'), values)},
               coords=dict(time=pd.date_range('2025-01-01', periods=8))).to_netcdf(path, engine='scipy')
    field = dict(name='rain', unit='mm')
    row = dict(ref=(path, '', None, None), bytes=path.stat().st_size, format='NetCDF', fields=[field],
               recommendation_cutoff='2025-01-04')
    scan = dict(rows=[row], on_demand=True)
    pair = dict(fields=['D1.F1'], pair_details=[dict(id='D1.F1', unit='mm')])
    recommendations.attach_samples(scan, [pair])
    request = service.preview(dict(stage='recommendation', tasks=[dict(context=pair)]))
    body = json.loads(request.body)
    published = json.loads(body['messages'][1]['content'])['tasks'][0]['context']['pair_details'][0]
    samples = pair['pair_details'][0]['perturbed_samples']
    assert len(samples) == published['sample_summary']['n'] == 48
    assert 'perturbed_samples' not in published
    assert all(any(100*i*.98 <= value <= (100*i+99)*1.02 for value in samples) for i in range(3))
    assert max(samples) <= 299*1.02
    assert len(request.body) + body['max_tokens'] + service.DEEPSEEK_CHAT_OVERHEAD <= 1_000_000


def test_recommendation_is_checked_again_at_send(monkeypatch):
    from ecodata.desktop import service

    approved = service.preview(dict(stage='recommendation', tasks=[]))
    reserved = json.loads(approved.body)['max_tokens'] + service.DEEPSEEK_CHAT_OVERHEAD
    monkeypatch.setattr(service, 'DEEPSEEK_CONTEXT_LIMIT', len(approved.body) + reserved - 1)
    with pytest.raises(service.RequestCapacityError):
        service.send(approved, approved.digest, mock=True)


def test_recommendation_context_budget_blocks_an_oversized_catalogue(monkeypatch):
    from ecodata.desktop import service

    monkeypatch.setattr(service, 'DEEPSEEK_CONTEXT_LIMIT', service.DEEPSEEK_CHAT_OVERHEAD + 30_000)
    with pytest.raises(service.RequestCapacityError, match='超过 100 万 token'):
        service.preview(dict(stage='recommendation', tasks=[], shared_algorithm_catalogue={'A': '降水' * 4000}))


def test_old_public_spatial_entry_consumes_prepared_graph_and_hides_held_labels(tmp_path):
    from test_spatial_relationship_fusion import fixture,BUDGET
    items,request,_=fixture()
    payloads=[]
    def provider(payload):
        payloads.append(payload)
        assert payload['resources']['observations_summary']['positions']<5
        assert 'observations' in payload['resources']['named_ports']
        return dict(graph=dict(nodes=[dict(id='estimate',algorithm='spatial.idw',parents=['observations']),
            dict(id='blend',algorithm='spatial.blend',parents=['estimate','source:0'])],output='blend'),reason='Functional edge test')
    with recommendation_session(provider):
        result=api.process_current_input(items,dict(request,initial_algorithms=['spatial.idw']),tmp_path/'run',budget=BUDGET)
    assert not has_recommender()
    assert len(payloads)==1
    receipt=json.loads((tmp_path/'run/prepared_recommendation.json').read_text())
    assert receipt['status']=='SEARCH_PROPOSAL'
    assert result['recommendation_validation'][0]['status']=='PASS'
    assert not json.loads((tmp_path/'run/request.json').read_text())['request']['initial_algorithms']


@pytest.mark.parametrize('route',['windowed_grid_recipe','pair_processing','observation_gap_search',
    'original_engineering','native_reference_search','station_grid','indexed_table_recipe','independent_grid_search','local'])
def test_legacy_plan_is_search_admission_not_fixed_recipe_release(route,monkeypatch):
    from ecodata.desktop import recommendations,release_gate,catalog_decision
    task=dict(id='C1:fusion',candidate='C1',operation='fusion',route=route,prepared_graph_service=True,
        allowed_recipes=[dict(id='R1',name='legacy preparation',steps=['units.harmonize','spatial.blend'])],
        context=dict(fields=['D1.F1'],pair_details=[dict(physical_family='temperature')]))
    plan=dict(tasks=[task],target_model=dict(id='data_only'))
    rows=recommendations.validate(dict(recommendations=[dict(task='C1:fusion',recipe='R1')]),plan)
    monkeypatch.setattr(recommendations,'assert_current',lambda scan:None)
    monkeypatch.setattr(catalog_decision,'local_fields',lambda scan,approved:({'D1.F1':(0,'D1.F1',dict(name='temperature'))},None))
    recommendations.review_holdouts({}, {}, plan,rows,{('C1','fusion'):dict(route=route)})
    assert release_gate.selectable(rows[0]) and not release_gate.allowed(rows[0])
    assert rows[0]['autonomous_recommendation']


def test_failed_online_proposal_continues_lawful_search_without_relaxing_quality(tmp_path):
    from test_spatial_relationship_fusion import fixture,BUDGET
    inputs,request,_=fixture()
    def failing(payload):raise TimeoutError('Functional transport failure')
    with recommendation_session(failing):
        result=api.process_current_input(inputs,request,tmp_path/'run',budget=BUDGET)
    receipt=json.loads((tmp_path/'run/prepared_recommendation.json').read_text())
    assert receipt['status']=='RECOMMENDATION_FAILED_OPEN_SEARCH_CONTINUES'
    assert result['product'] and not result['recommendation_validation']


@pytest.fixture
def scanned_input(tmp_path):
    from ecodata.desktop.scan import Scanner
    source = tmp_path / "observations.csv"
    source.write_text("time,temperature\n2024-01-01,281\n", encoding="utf8")
    checked, _ = Scanner().scan(source)
    return checked


def test_selected_workflow_owns_request_local_provider(monkeypatch,tmp_path,scanned_input):
    from ecodata.desktop import selected_processing,service
    provider=lambda payload:None
    monkeypatch.setattr(service,'prepared_graph_provider',lambda *args:provider)
    seen=[]
    monkeypatch.setattr(selected_processing,'_run',lambda *a,**kw:seen.append(has_recommender()) or {})
    selected_processing.run(scanned_input,[('C1:fusion',dict(autonomous_recommendation=True))],tmp_path)
    assert seen==[True] and not has_recommender()
    selected_processing.run(scanned_input,[('C1:fusion',dict(autonomous_recommendation=True))],tmp_path,mock=True)
    assert seen==[True,False] and not has_recommender()


@pytest.mark.parametrize('selection', [dict(autonomous_recommendation=True),
    dict(recommended_graphs=[dict(id='baseline', scope=dict(variable='precipitation'),
                                  graph=dict(nodes=[], output='source:0'))])])
def test_precipitation_registry_selection_reaches_search_without_legacy_blend(monkeypatch, tmp_path, selection):
    import numpy as np
    import xarray as xr
    from ecodata.desktop import independent_alignment, local_search

    days = np.arange('2024-01-01', '2024-01-04', dtype='datetime64[D]')
    grid = xr.Dataset({'precipitation': (('time', 'lat', 'lon'), np.ones((3, 2, 2))),
                       'time_bounds': (('time', 'bounds'), np.column_stack((days, days + 1)))},
                      coords=dict(time=days, lat=[0., 1.], lon=[0., 1.]))
    sources = [grid.copy(), grid.copy()]
    monkeypatch.setattr(independent_alignment, 'assert_current', lambda _: None)
    monkeypatch.setattr(independent_alignment, 'prepare', lambda *args: (
        [{'product': 'left'}, {'product': 'right'}], {}, sources, sources, {}, {}, 0, days, days[-1:]))

    class SearchReached(RuntimeError):
        pass

    def submit(inputs, request, folder, **kwargs):
        assert len(inputs) == 2
        raise SearchReached

    monkeypatch.setattr(local_search, 'submit', submit)
    task = dict(route='independent_grid_search', recipes=[['fusion.series_missing_fallback']], seeds=[], **selection)
    with pytest.raises(SearchReached):
        independent_alignment.run({}, [('C1:fusion', task)], tmp_path)


def test_original_workbench_owns_same_request_local_provider(monkeypatch,tmp_path,scanned_input):
    from ecodata.desktop import service
    monkeypatch.setattr(service,'prepared_graph_provider',lambda *args:lambda payload:None)
    seen=[]
    monkeypatch.setattr(service,'_run_original_workbench',lambda *a,**kw:seen.append(has_recommender()) or {})
    service.run_original_workbench(scanned_input,'swat_plus',tmp_path,recommendations=[dict(autonomous_recommendation=True)])
    assert seen==[True] and not has_recommender()


def test_registry_session_does_not_escape_after_exception():
    with pytest.raises(ValueError):
        with recommendation_session(lambda payload:None):
            assert has_recommender();raise ValueError('stop')
    assert not has_recommender()

def test_static_entry_uses_same_graph_service_without_fabricated_time(tmp_path):
    import numpy as np
    import xarray as xr
    field=xr.Dataset({'temperature':(('lat','lon'),280+np.arange(64).reshape(8,8)/10,
        dict(units='K',physical_variable='temperature',physical_definition='synthetic boundary fixture',data_kind='continuous',spatial_semantics='point'))},
        coords={'lat':np.arange(8.)+30,'lon':np.arange(8.)+110},attrs={'crs':'EPSG:4326'})
    seen=[]
    def provider(payload):
        seen.append(payload)
        return dict(graph=dict(nodes=[],output='source:0'),reason='No extra processing assumed')
    request=dict(task='multisource',variable='temperature',physical_variable='temperature',unit='K',semantic_type='continuous',temporal_semantics='UNKNOWN')
    with recommendation_session(provider):
        result=api.submit_search([api.SearchInput('fixture.nc','primary',bytes(field.to_netcdf(engine='h5netcdf')))],request,None,tmp_path/'static',
            budget=dict(objective_limit=8,total_call_limit=12,proposal_limit=8,wall_seconds=8),seed=11)
    assert seen and result.get('product'),result
    assert result['static_protocol']['synthetic_timestamp'] is False
    assert result['delivery_status']=='BASELINE_RETAINED'
    with xr.open_dataset(result['product']) as product:
        assert 'time' not in product.dims
        xr.testing.assert_allclose(field,product.load())
    receipt=json.loads((tmp_path/'static/search/prepared_recommendation.json').read_text())
    assert receipt['status']=='SEARCH_PROPOSAL'

def test_old_static_windowed_entry_reaches_shared_numerical_search(tmp_path):
    import numpy as np
    import xarray as xr
    from ecodata.desktop import windowed_grid_recipe
    from test_desktop_joint_recipe_sampling import row,task_for
    paths=[];fields=[]
    for index in range(2):
        path=tmp_path/f'{index}.nc'
        attrs=dict(units='degC',physical_definition='synthetic comparable point temperature',spatial_semantics='point')
        ds=xr.Dataset({'temperature':(('lat','lon'),10+np.arange(64).reshape(8,8)/10+index,attrs)},
            coords={'lat':30+np.arange(8.)*.1,'lon':110+np.arange(8.)*.1},attrs={'crs':'EPSG:4326'})
        ds.to_netcdf(path,engine='h5netcdf');paths.append(path)
        fields.append(dict(name='temperature',unit='degC',**attrs))
    scan=dict(rows=[row(path,'NetCDF',field) for path,field in zip(paths,fields)])
    task,_=task_for('windowed_grid_recipe',fields,'raster_task.spatial.bilinear')
    with recommendation_session(lambda payload:dict(graph=dict(nodes=[],output='source:0'))):
        result=windowed_grid_recipe.run(scan,'C1:fusion',task,tmp_path/'run','data_only',None)
    assert result['files'] and result['grid_searches']['C1:fusion']['selected_graph']
    protocol=json.loads((tmp_path/'run/spatial-search/static_protocol.json').read_text())
    assert not protocol['synthetic_timestamp']
    receipt=json.loads((tmp_path/'run/spatial-search/search/prepared_recommendation.json').read_text())
    assert receipt['status']=='SEARCH_PROPOSAL'

def test_prepared_agent_requests_evidence_and_revises_on_development_only(tmp_path):
    from test_spatial_relationship_fusion import fixture, BUDGET

    inputs, request, _ = fixture()
    calls = []

    def provider(payload):
        calls.append(payload)
        assert payload["reference_used"] is False
        assert len(payload["retained_samples"]) <= 24
        assert "final" not in payload and "paired_positions" not in payload["target"]
        if len(calls) == 1:
            check = dict(id="residual_relation", sources=["source:0", "observations"])
            return dict(action="inspect", checks=[check, check, dict(id="read_file")],
                        reason="Check spatial variation")
        if len(calls) == 2:
            assert payload["evidence_results"][0]["count"] > 0
            assert len(payload["evidence_results"]) == 1
            assert [check["status"] for check in payload["previous_feedback"]["checks"]] == [
                "EVIDENCE_RETURNED", "CACHED_CHECK", "INVALID_CHECK"
            ]
        if len(calls) == 3:
            assert payload["development_trials"][-1]["status"] == "REJECTED"
        if len(calls) == 4:
            assert payload["development_trials"][-1]["status"] == "PASS"
            assert payload["development_trials"][-1]["coverage"] == 1
            feedback = payload["development_trials"][-1]["paired_blocks"]
            assert feedback["count"] >= feedback["improved"] + feedback["degraded"] > 0
            block = (feedback["largest_gains"] + feedback["largest_losses"])[0]
            assert block["count"] > 0 and block["coverage"] == 1 and "candidate_bias" in block
            node = dict(id="renamed", algorithm="spatial.blend", parents=["source:0", "source:1"], parameters={})
            return dict(action="propose", graph=dict(nodes=[node], output="renamed"))
        if len(calls) == 5:
            assert payload["previous_feedback"]["status"] == "DUPLICATE_GRAPH"
            assert len(payload["development_trials"]) == 2
            return dict(action="stop", reason="Trial evaluated")
        node = dict(id="combine", algorithm="spatial.blend", parents=["source:0", "source:1"],
                    parameters={"weight": 3 if len(calls) == 2 else .5})
        return dict(action="propose", graph=dict(nodes=[node], output="combine"))

    with recommendation_session(provider):
        result = api.process_current_input(inputs, request, tmp_path / "run", budget=BUDGET)
    audit = result["fusion_agent_audit"]
    assert len(calls) == 5 and not audit["final_holdout_sent"]
    assert audit["attempts"][-1]["action"] == "stop"
    assert audit["stop_reason"] == "MODEL_STOPPED"
    assert audit["final"]["decision"]


def test_post_holdout_result_does_not_authorize_supplement():
    from ecodata.desktop.fallback_evidence import eligible

    row = dict(execution_release=dict(status="failed", blockers=[
        dict(field="D1.F1", reason="recipe_numeric_rejected")]))
    assert not eligible(row)
    row["execution_release"] = dict(status="pending", blockers=[dict(field="D1.F1", reason="insufficient_sample_coverage")])
    assert eligible(row)
    row["local_holdout_review"] = [dict(status="failed")]
    assert not eligible(row)


def test_online_output_review_omits_local_confirmation_and_agent_trace():
    from ecodata.desktop.service import review_summary

    result = dict(target_format="NetCDF", local={}, mode="fusion", source_formats=["NetCDF"],
                  grid_searches={"C1": dict(evidence=dict(selection_scores={"single": 1},
                      holdout_scores={"sample": "protected"}, fusion_agent_audit={"final": "protected"}))})
    summary = review_summary(result)
    assert summary["grid_fusion_evidence"]["C1"] == {"selection_scores": {"single": 1}}
    assert "protected" not in json.dumps(summary)


def test_desktop_transport_returns_scores_to_graph_only_model_reply(tmp_path, monkeypatch, scanned_input):
    from ecodata.desktop import deepseek_transport, selected_processing
    from test_spatial_relationship_fusion import fixture, BUDGET

    inputs, request, _ = fixture()
    calls = []

    def fetch(http_request, opener, stage, digest, progress):
        assert stage == "registered_graph"
        payload = json.loads(json.loads(http_request.data)["messages"][1]["content"])
        calls.append(payload)
        assert "final_evidence" not in payload
        if len(calls) == 1:
            response = dict(action="inspect", checks=[
                dict(id=check, sources=["source:0", "observations"])
                for check in ("pairing", "spatial_coverage", "residual_relation")
            ])
        elif len(calls) < 4:
            assert len(payload["evidence_results"]) == 3
            if len(calls) == 3:
                trial, = payload["development_trials"]
                assert trial["status"] == "PASS" and trial["metrics"]["RMSE"] > 0
                assert trial["paired_blocks"]["count"] > 0
            weight = .25 if len(calls) == 2 else .75
            # Older responses can contain a graph without an explicit action.
            response = dict(graph=dict(nodes=[dict(id="blend", algorithm="spatial.blend",
                parents=["source:0", "source:1"], parameters=dict(weight=weight))], output="blend"))
        else:
            first, revised = payload["development_trials"]
            assert first["key"] != revised["key"]
            assert first["metrics"]["RMSE"] != revised["metrics"]["RMSE"]
            response = dict(action="stop", reason="Compared both scored candidates.")
        return dict(choices=[dict(message=dict(content=json.dumps(response)))])

    def run_backend(scan, tasks, folder, progress, **options):
        return api.process_current_input(inputs, request, folder, budget=BUDGET)

    monkeypatch.setattr(deepseek_transport, "fetch", fetch)
    monkeypatch.setattr(selected_processing, "_run", run_backend)
    result = selected_processing.run(scanned_input, [("C1:fusion", dict(autonomous_recommendation=True))],
                                     tmp_path / "run", api_key="test-key")
    audit = result["fusion_agent_audit"]
    assert len(calls) == 4 and audit["attempts"][-1]["action"] == "stop"
    assert len(audit["development_trials"]) == 2 and not audit["final_holdout_sent"]
