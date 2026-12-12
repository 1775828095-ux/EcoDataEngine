import numpy as np
import pandas as pd

from ecodata.desktop import station_recommendation as sr


def test_partial_station_predictions_report_the_node_and_keep_full_coverage_gate():
    fit = pd.DataFrame(dict(station="A", grid_time=pd.date_range("2024-01-01", periods=12),
                            observed=np.arange(12.0), background=np.arange(12.0)))
    points = pd.DataFrame(dict(station="A", grid_time=pd.date_range("2024-02-01", periods=6),
                               observed=[0., 0., 0., 0., 0., 7.], background=[0., 0., 0., 0., 0., 7.]))
    trial = sr.Trial(fit, points, points.iloc[:0], {})
    graph = dict(nodes=[dict(id="clean", algorithm="quality.robust_spike_mask", parents=["source:0"],
                             parameters=dict(k_sigma=8.5, clip_mode="nan")),
                        dict(id="nonneg", algorithm="constraint.series_nonnegative", parents=["clean"],
                             parameters={})], output="nonneg")
    options = [dict(id="masked", correction="generated_graph", graph=graph),
               dict(id="background", correction=sr.UNCALIBRATED)]
    masked, original = sr.trial_scores(trial, options, dict(variable="precipitation", unit="mm", nonnegative=True))
    assert original["status"] == "scored"
    assert masked["status"] == "failed" and masked["count"] == 0
    assert sr._repairable_trial(masked)
    assert masked["failure"]["coverage"] == dict(required=6, finite=5, missing_keys=0, nonfinite=1)
    rows = {step["node"]: step for step in masked["failure"]["step_outputs"]}
    assert rows["clean"]["nonfinite"] == rows["nonneg"]["nonfinite"] == 1
    assert [block["prediction_coverage"]["finite"] for block in masked["time_blocks"]] == [2, 2, 1]


def test_station_coverage_distinguishes_absent_keys_from_nonfinite_and_ignores_unlabelled_truth():
    points = pd.DataFrame(dict(station="A", grid_time=pd.date_range("2024-02-01", periods=4),
                               observed=[1., 0., 0., np.nan]))
    keys = pd.MultiIndex.from_frame(points.iloc[[0, 1]][["station", "grid_time"]])
    assert sr._prediction_coverage(points, pd.Series([2., np.nan], index=keys)) == dict(
        required=3, finite=1, missing_keys=1, nonfinite=1)


def test_deepseek_revision_keeps_and_runs_both_nodes_on_the_same_points():
    import json
    from ecodata.desktop import recommendations, service

    fit = pd.DataFrame(dict(station='A',grid_time=pd.date_range('2024-01-01',periods=12),
                            observed=np.full(12,282.),background=np.full(12,280.)))
    points = fit.iloc[:6].assign(grid_time=pd.date_range('2024-02-01',periods=6))
    trial = sr.Trial(fit,points,points.iloc[:0],{})
    method = sr.TIME_METHODS[0]
    protocol = dict(source_count=1,variable='air_temperature',
                    components=recommendations.paired_station_graph_components(nonnegative=True))
    task = dict(id='C1:fusion',operation='fusion',graph_protocol=protocol,allowed_recipes=[],
                development_trials=[],revision_components={'time_matching':{method:'exact'},'correction':{}})
    payload = dict(stage='recommendation',station_trial_selection=True,tasks=[task],
                   shared_algorithm_catalogue=recommendations.shared_algorithm_catalogue())
    graph = dict(nodes=[
        dict(id='bias',algorithm='bias.prior_series_ratio',parents=['source:0'],parameters={}),
        dict(id='output',algorithm='fusion.series_missing_fallback',parents=['bias','source:0'],
             parameters={'primary_index':0}),
    ],output='output')
    assert graph['nodes'][1]['algorithm'] not in protocol['components']
    preview = service.preview(payload)
    packet = json.loads(json.loads(preview.body)['messages'][1]['content'])
    assert set(packet['shared_algorithm_catalogue']) == set(payload['shared_algorithm_catalogue'])
    assert 'components' not in packet['tasks'][0]['graph_protocol']
    assert 'revision_components' not in packet['tasks'][0]
    assert 'allowed_recipes' not in packet['tasks'][0]
    assert packet['tasks'][0]['time_matching_rules'] == {method:'exact'}
    decoded = recommendations.validate(dict(recommendations=[
        dict(task=task['id'],recipe='retain_grid',reason='试用新组合',revision=dict(time_matching=method,graph=graph))
    ]),payload)
    received = []
    def confirm(_, request):
        received.append(request)
        return dict(recommendations=[dict(task=task['id'],id='DS-revision')])
    request = dict(variable='air_temperature',unit='K',nonnegative=True)
    rows = sr.review_revisions(decoded,{task['id']:task},{task['id']:trial},{task['id']:request},{},confirm,None,
                               protocols={task['id']:protocol})
    assert rows[0]['id']=='DS-revision'
    score = received[0]['tasks'][0]['development_trials'][0]
    assert score['graph']==graph and score['count']==6 and score['candidate']['RMSE']==0
    counts = service.recommendation_catalogue_counts(payload)
    assert set(counts)=={'registered','executable'}
    assert counts['registered']>=counts['executable']>len(protocol['components'])


def test_manual_graph_packet_uses_catalogue_without_alignment_shortlist():
    import json
    from ecodata.desktop import recommendations, service

    catalogue = recommendations.shared_algorithm_catalogue()
    summary = dict(stage='algorithm',tasks=[dict(candidate='C1',operation='align_time',methods=['temporal.semantic'])],
                   field_workflow_tasks=[dict(id='C1:align_time',field_workflow_protocol={
                       'sources':[dict(id='source:0',field_id='D1.F1')]} )],
                   shared_algorithm_catalogue=catalogue)
    preview = service.preview(summary)
    packet = json.loads(json.loads(preview.body)['messages'][1]['content'])
    assert 'methods' not in packet['tasks'][0]
    assert set(packet['shared_algorithm_catalogue'])==set(catalogue)
    assert json.loads(preview.summary)['tasks'][0]['methods']==['temporal.semantic']


def test_partial_graph_feedback_reaches_model_alongside_scored_alternative(tmp_path, monkeypatch):
    import json
    from ecodata.desktop import deepseek_transport, recommendations
    from test_desktop_station_recommendation import station_input

    scan, _, decisions, plan, gated = station_input(tmp_path, withheld=25)
    reserve = sr.reserve_trial

    def reserve_with_spike(scan, task):
        trial, methods = reserve(scan, task)
        trial.development = trial.development.copy()
        trial.development.iloc[-1, trial.development.columns.get_loc("background")] = 340.
        return trial, methods

    feedback = []
    def fetch(request, opener, stage, digest, progress):
        payload = json.loads(json.loads(request.data)["messages"][1]["content"])
        task, = payload["tasks"]
        if stage == "station_proposal" and "repair_feedback" in payload:
            feedback.append(payload["repair_feedback"])
            reply = {"action": "stop"}
        elif stage == "station_proposal":
            time = next(iter(task["time_matching_rules"]))
            reply = dict(proposals=[
                dict(task=task["id"], time_matching=time, correction=sr.UNCALIBRATED),
                dict(task=task["id"], time_matching=time, graph=dict(
                    nodes=[dict(id="mask", algorithm="quality.robust_spike_mask", parents=["source:0"],
                                parameters=dict(k_sigma=8.5, clip_mode="nan"))], output="mask"))])
        else:
            reply = dict(recommendations=[dict(task=task["id"], recipe="retain_grid", reason="保留背景")])
        return dict(id="fixture", choices=[dict(message=dict(content=json.dumps(reply)))])

    monkeypatch.setattr(sr, "reserve_trial", reserve_with_spike)
    monkeypatch.setattr(deepseek_transport, "fetch", fetch)
    recommendations.recommend_plan(plan, decisions, scan=scan, gated=gated, api_key="test-only")
    packet, = feedback
    scored, failed = packet["development_trials"][:2]
    assert scored["status"] == "scored"
    assert failed["failure_reason"] == "recipe_output_missing_on_reference"
    assert failed["failure"]["coverage"]["nonfinite"] == 1
    assert failed["failure"]["step_outputs"][-1]["algorithm"] == "quality.robust_spike_mask"
