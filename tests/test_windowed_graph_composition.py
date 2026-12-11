"""Synthetic control cases for sampled two-grid DAGs, not environmental accuracy."""
import numpy as np
import pytest
import xarray as xr

from ecodata.desktop import recipe_trials,recommendations,windowed_grid_recipe as windows

ALIGN='raster_task.spatial.bilinear'
PROTOCOL=dict(version='registered_graph_v1',source_count=2,alignments=[ALIGN],variable='air_temperature')


def test_sampling_exact_grid_cells_does_not_spread_adjacent_nan():
    import pandas as pd
    from ecodata.algorithms.spatial_fusion_task import sample

    times = pd.date_range('2022-06-10',periods=2)
    values = np.array([[[1.,np.nan],[3.,4.]],[[5.,np.nan],[7.,8.]]])
    ds = xr.Dataset({'temperature':(('time','lat','lon'),values)},
                    coords={'time':times,'lat':[1.,2.],'lon':[3.,4.]},attrs={'crs':'EPSG:4326'})
    actual = sample(ds,'temperature',times,np.array([[3.,1.],[4.,1.],[3.5,1.5],[4.,2.]]))
    np.testing.assert_array_equal(actual,[[1.,np.nan,np.nan,4.],[5.,np.nan,np.nan,8.]])


def option(parents,share=.8):
    return dict(task='C1:fusion',recipe='generated_graph',alignment=ALIGN,
                graph=dict(nodes=[dict(id='filter',algorithm='spatial.median_filter',
                                       parents=[parents[0]],parameters={}),
                                  dict(id='combine',algorithm='fusion.primary_weighted_mean',
                                       parents=['filter',parents[1]],parameters=dict(primary_index=0,primary_share=share))],
                           output='combine'))


def test_graph_contract_preserves_alternative_edges_and_scopes_rejections():
    plan=dict(tasks=[dict(id='C1:fusion',operation='fusion',context={},allowed_recipes=[],graph_protocol=PROTOCOL)])
    a=option(['source:0','source:1'])
    b=option(['source:1','source:0'])
    missing=option(['source:8','source:1'])
    rows=recommendations.validate(dict(recommendations=[missing,a,b,a,dict(a,alignment='unknown')]),plan)
    assert len(rows)==2 and len({row['id'] for row in rows})==2
    assert [row['graph'] for row in rows]==[a['graph'],b['graph']]
    assert all(len(row['rejected_graph_reasons'])==2 for row in rows)
    tried={recipe_trials.revision_key(rows[0])}
    replies=iter([a,b])
    choice=recipe_trials.request_revision(lambda request:next(replies),'C1:fusion',rows[0],{},[],[],{},
                                          protocol=PROTOCOL,tried=tried)
    assert choice['graph']==b['graph'] and choice['alignment']==ALIGN
    stop=iter([{'recipe':None}])
    assert recipe_trials.request_revision(lambda request:next(stop),'C1:fusion',rows[0],{},[],[],{},
                                          protocol=PROTOCOL,tried=tried) is None
    with pytest.raises(ValueError,match='topological'):
        recommendations.validate(dict(recommendations=[missing]),plan)


def test_distinct_graphs_run_on_same_window_and_reach_shared_search(tmp_path):
    from test_desktop_joint_recipe_sampling import row,task_for
    from ecodata.algorithms.platform_search import platform_registry
    from contextlib import ExitStack
    from scipy.ndimage import median_filter

    source=np.arange(128.,dtype=float).reshape(16,8)
    source[4,4]+=80
    fields=[];rows=[]
    for i,values in enumerate((source,source+3)):
        attrs=dict(units='degC',physical_definition='synthetic same temperature',spatial_semantics='point')
        path=tmp_path/f'grid-{i}.nc'
        xr.Dataset({'temperature':(('lat','lon'),values,attrs)},coords=dict(lat=30+np.arange(16.)*.1,
                   lon=110+np.arange(8.)*.1),attrs={'crs':'EPSG:4326'}).to_netcdf(path,engine='h5netcdf')
        fields.append(dict(name='temperature',unit='degC',**attrs));rows.append(row(path,'NetCDF',fields[-1]))
    task,_=task_for('windowed_grid_recipe',fields,ALIGN)
    scan=dict(rows=rows)
    graphs=[recommendations.validate_graph_option(option(p),PROTOCOL) for p in
            (['source:0','source:1'],['source:1','source:0'])]
    with ExitStack() as stack:
        a,b,window,times=windows.pair(stack,scan,task)
        left,right,affine=windows.read_pair(a,b,window,times[0],windows.ALIGN[ALIGN])
        out,trace=windows.window_algorithm_graph(platform_registry(),graphs[0]['graph'],task,a,affine,None,left,right)
        expected=.8*median_filter(left,size=3,mode='nearest')+.2*right
        np.testing.assert_allclose(out[2:-2,2:-2],expected[2:-2,2:-2])
        assert trace
    reports=[windows.review(scan,dict(task,trial_graph=g['graph'],window_trial_seed=37),[ALIGN]) for g in graphs]
    assert all(r['graph_execution'] and r['sampled_scores'] for r in reports)
    assert [m['unit'] for m in reports[0]['sampled_scores']]==[m['unit'] for m in reports[1]['sampled_scores']]
    assert reports[0]['sampled_scores'][0]['candidate']['RMSE']!=reports[1]['sampled_scores'][0]['candidate']['RMSE']
    result=windows.run(scan,'C1:fusion',dict(task,recipes=[[],[]],recommended_graphs=graphs),tmp_path/'result','data_only',None)
    search=result['grid_searches']['C1:fusion']
    assert len(search['recommendation_validation'])==2
    assert all(receipt['status']=='PASS' for receipt in search['recommendation_validation'])
    assert search['delivery_status']=='BASELINE_RETAINED' and result['files']


@pytest.mark.parametrize("method",["raster_task.spatial.nearest",ALIGN,"spatial.regrid.conservative"])
def test_window_preparation_is_identical_for_opposite_latitude_storage(method):
    from affine import Affine
    from ecodata.spatial.regridding import reconstruction_grid_input
    from rasterio.crs import CRS
    a=Affine(.1,0,110.,0,-.1,35.)
    b=a@Affine.translation(0,9)@Affine.scale(1,-1)
    v=np.arange(9*12.,dtype=float).reshape(9,12)
    crs=CRS.from_epsg(4326)
    result=reconstruction_grid_input(v,a,crs,windows.ALIGN[method])
    flipped=reconstruction_grid_input(v[::-1],b,crs,windows.ALIGN[method])
    np.testing.assert_allclose(result,flipped[::-1])


def test_validate_graph_option_rejects_alignment_inside_graph_nodes():
    entry = dict(
        task='C1:fusion',
        recipe='generated_graph',
        alignment=ALIGN,
        graph=dict(
            nodes=[dict(id='a', algorithm=ALIGN, parents=['source:1'], parameters={})],
            output='a',
        ),
        reason='invalid placement',
    )
    with pytest.raises(ValueError, match='Alignment algorithm belongs in alignment'):
        recommendations.validate_graph_option(entry, PROTOCOL)


def test_retry_bayesian_reviews_recovers_joint_grid_holdout_unavailable(tmp_path):
    import pandas as pd
    import xarray as xr
    from ecodata.desktop import catalog_decision, discovery, release_gate
    from ecodata.desktop.scan import Scanner

    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    attrs = {"units": "K", "standard_name": "air_temperature", "physical_definition": "air temp",
             "spatial_semantics": "point", "temporal_semantics": "instantaneous"}
    xr.Dataset(
        {"air_temperature": (("time", "lat", "lon"), np.full((10, 16, 8), 285.0), attrs)},
        coords={"time": dates, "lat": 30.0 + np.arange(16.0) * 0.1, "lon": 110.0 + np.arange(8.0) * 0.1},
        attrs={"crs": "EPSG:4326"},
    ).to_netcdf(tmp_path / "grid_a.nc", engine="h5netcdf")
    xr.Dataset(
        {"air_temperature": (("time", "lat", "lon"), np.full((10, 8, 4), 287.0), attrs)},
        coords={"time": dates, "lat": 30.0 + np.arange(8.0) * 0.2, "lon": 110.0 + np.arange(4.0) * 0.2},
        attrs={"crs": "EPSG:4326"},
    ).to_netcdf(tmp_path / "grid_b.nc", engine="h5netcdf")

    scan, _ = Scanner().scan(tmp_path)
    scan["on_demand"] = True
    summary, _ = discovery.discover(scan, "data_only")
    fields, detail = catalog_decision.local_fields(scan, summary)
    temp_fields = [it for it in fields.values() if it[2]["name"] == "air_temperature"]
    pair, local = discovery.describe_pair(scan, "C1", temp_fields[0], temp_fields[1], "data_only", detail)
    approved = dict(summary, candidates=[pair])
    decisions = [dict(candidate="C1", action="fusion", physical_quantity="air_temperature")]
    checked, gated = discovery.check(scan, {"C1": local}, {"decisions": decisions}, approved, sampled_workflow=True)
    plan = recommendations.make_request(scan, approved, checked, gated, sampled_workflow=True)
    bad_graph = dict(
        nodes=[dict(id='n0', algorithm='fusion.primary_weighted_mean', parents=['source:0', 'source:1'],
                    parameters=dict(primary_index=9, primary_share=0.8))],
        output='n0',
    )
    row = dict(
        task='C1:fusion',
        id='generated_graph',
        name='weighted',
        steps=['fusion.primary_weighted_mean'],
        alignment=ALIGN,
        graph=bad_graph,
        recommendation_origin='deepseek',
    )
    rows = [row]
    recommendations.review_holdouts(scan, approved, plan, rows, gated)
    assert rows[0]['local_holdout_review'][0]['basis'] == 'joint_grid_holdout_unavailable'
    recommendations.retry_bayesian_reviews(scan, approved, plan, rows, gated, mock=True, api_key='', progress=None)
    assert any(release_gate.selectable(item) for item in rows)
    assert any(item.get('search_admission', {}).get('status') == 'SEARCH_ONLY' for item in rows)


@pytest.mark.parametrize("numeric_first", [False, True], ids=["initial-execution-error", "execution-error-after-scoring"])
def test_graph_repair_keeps_execution_errors_out_of_sampling(monkeypatch, numeric_first):
    import json
    from ecodata.desktop import sampling_risk, service

    reason = "Source index exceeds the number of available inputs"
    unavailable = dict(status="pending", basis="joint_grid_holdout_unavailable", reason=reason)

    def scored_report(failed):
        audit = sampling_risk.evaluate_bayesian_recipe(
            4, "window", lambda i: {"rule": "recipe_score_below_single_source"} if failed else None, seed=1)
        return dict(status=audit["status"], acceptance_sampling=audit, sampled_scores=[])

    initial = scored_report(True) if numeric_first else unavailable
    task = dict(id="C1:fusion", candidate="C1", operation="fusion", bayesian_recipe_gate=True,
                graph_protocol=PROTOCOL, allowed_recipes=[])
    plan = dict(target_model={"id": "test"}, tasks=[task])
    gated = {("C1", "fusion"): {"route": "windowed_grid_recipe"}}
    first = recommendations.validate_graph_option(option(["source:0", "source:1"]), PROTOCOL)
    rows = [dict(first, task=task["id"], local_holdout_review=[initial],
                 execution_release={"status": initial["status"]})]
    requests, scopes = [], []

    def send(preview, *args, **kwargs):
        requests.append(json.loads(preview.summary))
        return option(["source:1", "source:0"]) if len(requests) == 1 else {"recipe": None}

    def review(scan, approved, plan, candidates, executions):
        scopes.append(executions["C1", "fusion"].get("bayesian_review_scope"))
        report = unavailable if numeric_first else scored_report(False)
        candidates[0].update(local_holdout_review=[report],
                             execution_release={"status": "pending" if numeric_first else "released"})

    monkeypatch.setattr(service, "send", send)
    monkeypatch.setattr(recommendations, "review_holdouts", review)
    monkeypatch.setattr(recipe_trials, "review", lambda *args, **kwargs: initial)
    recommendations.retry_bayesian_reviews({}, {}, plan, rows, gated, mock=False, api_key="test", progress=None)
    assert len(requests) == len(scopes) == 1
    if numeric_first:
        assert scopes[0]["population"] == 4
        assert requests[0]["bias_evidence"]["population"] == 4
        assert rows[0]["local_holdout_review"][0]["reason"] == reason
        assert rows[0]["bayesian_revision_status"] == "scoring_unavailable"
        history, = rows[0]["bayesian_revision_history"]
        assert history["development_trial"]["formal_review"]["reason"] == reason
        assert any(row.get("search_admission", {}).get("status") == "SEARCH_ONLY" for row in rows)
    else:
        assert scopes[0] is None
        evidence = requests[0]["bias_evidence"]
        assert evidence["reason"] == reason
        assert requests[0]["current_development"] is None
        assert all(evidence.get(key) is None for key in ("population", "scored", "failed", "posterior_probability"))
        assert rows[0]["execution_release"]["status"] == "released"


@pytest.mark.parametrize(("population", "indices", "prior_size", "prior_indices"), [
    (2, [0], 3, [0]),   # Same index can belong to a different population.
    (2, [2], 2, [0]),
    (2, [0], 2, [-1]),
])
def test_revision_scope_declines_incompatible_sampling_history(population, indices, prior_size, prior_indices):
    audit = dict(population=population, inspected_indices=indices)
    previous = dict(population=prior_size, previous=prior_indices, development_new=[])
    assert recipe_trials.revision_scope(audit, previous) is None


def test_same_size_different_review_units_cannot_share_a_scope():
    from ecodata.desktop import sampling_risk

    audit = dict(population=4, inspected_indices=[0], unit="station")
    scope = recipe_trials.revision_scope(audit)
    assert recipe_trials.revision_scope(dict(audit, unit="grid_block"), scope) is None
    with pytest.raises(ValueError, match="回检单元与锁定总体不一致"):
        sampling_risk.evaluate_revision_sample(4, "grid_block", lambda index: None, scope)
