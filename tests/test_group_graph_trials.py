"""End-to-end local computation with controlled online responses."""
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.dynamic_regime_selection import build_observable_pair_frame, resolve_scale_budget
from ecodata.algorithms.registered_graph import graph_signature
from ecodata.desktop import group_graph_trials as gt, service, recipe_trials, recommendations
from ecodata.desktop.sampled_grid import _stream_graph
from ecodata.desktop.windowed_grid_recipe import promote_grouped


@pytest.mark.parametrize("transport",["desktop","prepared"])
def test_new_graph_only_for_weak_group(monkeypatch,transport):
    from ecodata.algorithms.group_optimization import optimize
    from ecodata.algorithms.dynamic_regime_selection import RegimeNode
    a = np.tile(np.arange(60,dtype=float),20)
    days = np.repeat(np.arange(20),60)
    truth = a+np.where(a<10,1,np.where(a<30,.3,0))
    graph = next(gt.grid_seeds())
    graph["nodes"][0]["parameters"]["primary_share"] = .7
    sent = []
    def reply(preview,*args,**kwargs):
        payload=json.loads(preview.summary)
        sent.append(payload)
        assert "fusion.primary_weighted_mean" in payload["shared_algorithm_catalogue"]
        assert "truth" not in payload and "confirmation" not in payload
        assert payload["phase"]=="group_graph_search"
        assert payload["group_evidence"]["rows"]==200
        return dict(graphs=[gt.unary("not_registered")] if len(sent)==1 else [graph])
    monkeypatch.setattr(service,"send",reply)
    def execute(key,g):
        return a+1-g["nodes"][0]["parameters"]["primary_share"],dict()
    options = (dict(api_key="mock") if transport=="desktop" else
               dict(provider=service.prepared_graph_provider("mock")))
    trials=gt.GraphTrials("temperature","K",2,execute,[],**options)
    x=build_observable_pair_frame(a,a+1)
    tree=RegimeNode(node_id="root",condition=dict(feature="source_0",op="<",threshold=10),
        left=dict(node_id="good"),right=dict(node_id="other",condition=dict(feature="source_0",op="<",threshold=30),
        left=dict(node_id="weak"),right=dict(node_id="ok")))
    result,log=optimize(tree,x,dict(a=a,b=a+1),truth,days,days<10,days>=10,"a",
        resolve_scale_budget(len(a),days),.01,.5,graph_trials=trials)
    assert result.left.candidate_id=="b"
    assert result.right.left.candidate_id==graph_signature(graph),log
    assert len(sent)==2 and sent[1]["previous_attempts"][0]["status"]=="REJECTED"
    assert "graph_trials" not in log["groups"][0]


def test_development_diagnosis_ignores_confirmation():
    x=np.arange(200,dtype=float)
    sample=np.arange(100)
    features=build_observable_pair_frame(x,x+1)
    budget=resolve_scale_budget(200,np.arange(200),scale_tier="small")
    calls=[]
    def run(truth):
        trials=gt.GraphTrials("temperature","K",2,lambda k,g:(calls.append(k) or x+.4,{}),gt.grid_seeds())
        return gt.development_feedback(features,dict(a=x,b=x+1),truth,"a",sample,budget,trials)
    truth=x+(x>=25)
    result=run(truth)
    assert result["action"]=="local_search" and not calls
    truth[100:]=1e9
    assert result==run(truth)
    wide=run(x+.4)
    assert wide["action"]=="global_search" and wide["added"]>0 and calls


def test_monthly_graph_supplements_only_preceding_pairs(tmp_path,monkeypatch):
    from ecodata.desktop import paired_regimes, station_grid
    dates=pd.date_range("2019-01-01",periods=60,freq="MS")
    b=np.arange(1.,61.)
    raw=pd.DataFrame(dict(station="x",grid_time=dates,time=dates,observed=b*2,background=b,
                          latitude=34.,longitude=104.))
    path=tmp_path/"application_input.nc"
    xr.Dataset({"precipitation":("time",b[24:],{"units":"mm"})},coords=dict(time=dates[24:])).to_netcdf(path)
    station=dict(station="x",paired_protocol=dict(train_times=dates[21:24],test_times=dates[48:]),
                 candidate_frozen_before_confirmation=True,candidate_product=path,best=dict(key="s0",quality=dict(status="PASS")))
    graph=gt.unary("bias.prior_series_monthly_ratio")
    request=dict(variable="precipitation",unit="mm",nonnegative=True,time_matching=station_grid.EXACT,
                 recommended_graphs=[dict(graph=graph)])
    def capture(x,preds,*args,**kwargs):
        assert graph_signature(graph) in preds
        np.testing.assert_allclose(preds[graph_signature(graph)],b[24:]*2)
        return dict(verdict="PRUNED_TO_GLOBAL")
    monkeypatch.setattr(paired_regimes,"recommend_regime_plan",capture)
    result,_=paired_regimes.evaluate(raw.iloc[21:],station,request,tmp_path,api_key=None,
                                     history={station_grid.EXACT:raw.iloc[:21]})
    assert result["graph_support"][graph_signature(graph)]["added_pairs"]==9


def test_transfer_requires_verified_gate_and_no_prior_winner():
    task=dict(mutation_reservation=dict(status="RESERVED",frozen_before_recommendation_review=True))
    report=dict(verdict="DYNAMIC_VALIDATED",delivery_review=dict(recommended=True),batch_review=dict(status="checked"))
    search=dict(delivery_status="BASELINE_RETAINED")
    from ecodata.desktop.discovery import MODELS
    for model in (*MODELS, "CAMx", "SWAT+", "MODFLOW 6"):
        assert promote_grouped(task,report,search,model)
        assert not promote_grouped(dict(task,holdout_lock_error="overlap"),report,search,model)
        assert not promote_grouped(task,dict(report,delivery_review=dict(recommended=False)),search,model)
    assert not promote_grouped(task,report,search,"unknown")
    assert not promote_grouped(dict(task,mutation_reservation=dict(status="INSUFFICIENT",
        frozen_before_recommendation_review=True)),report,search,"wrf")
    assert not promote_grouped(task,report,dict(delivery_status="ENHANCEMENT_RECOMMENDED"),"data_only")
    assert not promote_grouped(task,dict(report,batch_review=dict(status="failed")),search,"data_only")
    assert not promote_grouped(dict(task,validation_station_tasks=[{}]),report,search,"data_only")


def test_stream_rejects_temporal_and_unknown_reductions():
    with pytest.raises(ValueError,match="unsliced"):
        _stream_graph(gt.unary("bias.prior_series_affine"),False)
    assert _stream_graph(next(gt.grid_seeds()),False)["records"]["n0"]["parents"]==["s0","s1"]


def test_tolerance_scales_follow_the_reported_unit():
    assert recipe_trials.resolution_floor("air_pressure","Pa")==pytest.approx(
        100*recipe_trials.resolution_floor("air_pressure","hPa"))
    assert recipe_trials.resolution_floor("head","cm")==1e-12


def test_global_retry_is_frozen_before_confirmation():
    from ecodata.desktop.recommendations import recommend_regime_plan
    a = np.tile(np.arange(24, dtype=float), 60)
    days = np.repeat(np.arange(60), 24)
    sealed = days >= 45
    def run(offset):
        trials = gt.GraphTrials("air_temperature", "K", 2, lambda k,g: (a+.4, {}), gt.grid_seeds())
        return recommend_regime_plan(build_observable_pair_frame(a, a+1), dict(a=a, b=a+1),
            a+.4-offset*sealed, days, confirmation_mask=sealed, fixed_strata=np.zeros(len(a)),
            baseline_id="a", task_id="windowed_grid_fusion", variable="air_temperature",
            graph_trials=trials, refine_groups=True, review_unit="K")
    good, bad = run(0), run(.4)
    assert good["verdict"] == "GLOBAL_RETRY_VALIDATED"
    assert good["batch_review"]["status"] == "checked"
    assert good["frozen_tree"] == bad["frozen_tree"]
    assert bad["verdict"] == "GLOBAL_RETRY_FAILED"
