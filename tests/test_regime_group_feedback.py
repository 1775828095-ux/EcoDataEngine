import numpy as np
import pandas as pd
import pytest

from ecodata.algorithms.dynamic_regime_selection import (
    RegimeNode, RegimeCondition, representative_rows, resolve_scale_budget, refine_proposed_groups,
    ConfirmationLedger, run_dynamic_regime_workflow)


@pytest.mark.parametrize("tier", ["small", "medium", "large"])
def test_group_feedback_only_sees_sampled_development_and_bounds_refinement(tier):
    n = 4096
    x = np.tile(np.arange(64), 64)
    features = pd.DataFrame({"magnitude":x})
    blocks = np.repeat(np.arange(64), 64)
    eligible = blocks < 48
    truth = (x >= 30).astype(float)
    predictions = {"low":np.zeros(n), "high":np.ones(n)}
    budget = resolve_scale_budget(n, blocks, scale_tier=tier)
    sample = representative_rows(eligible, blocks, budget, 11)
    assert len(sample) < eligible.sum() and eligible[sample].all()
    def ask(trial):
        assert trial["sample_checks"]
        if trial["can_split"]:
            return RegimeNode(node_id="split", candidate_id="low",
                condition=RegimeCondition(feature="magnitude", op="<", threshold=30),
                left=RegimeNode(node_id="l", candidate_id="low"),
                right=RegimeNode(node_id="r", candidate_id="high"))
        return RegimeNode(node_id="leaf", candidate_id=min(trial["rmse"], key=trial["rmse"].get))
    def run(y):
        return refine_proposed_groups(RegimeNode(node_id="root", candidate_id="low"),features,
            predictions,y,blocks,eligible,budget,ask,seed=11,baseline="low")
    tree, log = run(truth)
    modified = truth.copy()
    modified[~eligible] = 1000
    assert run(modified) == (tree, log)
    assert tree.left.candidate_id == "low" and tree.right.candidate_id == "high"
    assert len(log) <= budget.trial_budget and not log[-1]["can_split"]


def test_confirmation_consumed_after_evaluation():
    x = np.arange(120.)
    data = pd.DataFrame({"magnitude":x})
    p = {"a":x,"b":x+1}
    blocks = np.repeat(np.arange(12),10)
    ledger = ConfirmationLedger()
    run_dynamic_regime_workflow(data,p,x,blocks,ledger=ledger)
    with pytest.raises(ValueError,match="already exposed"):
        run_dynamic_regime_workflow(data,p,x,blocks,ledger=ledger)


def test_classification_uses_authorized_rows_and_locally_partitions_before_recommendation():
    from ecodata.desktop.recommendations import classify_development_sample
    seen=[]
    def send(stage, payload):
        assert stage == "classify_inputs" and "candidate_algorithms" not in payload
        seen.append(payload)
        return {"groups":[{"name":"wet", "when":{"feature":"background","op":">","threshold":3}}]}
    x=pd.DataFrame({"background":np.tile(np.arange(8),10)})
    out=classify_development_sample(x,np.repeat(np.arange(10),8),{"id":"fusion"},send)
    assert len(seen)==1 and sorted(g["count"] for g in out["group_profiles"].values())==[40,40]
    assert out["classification"]["condition"]["feature"]=="background"
    assert all("field_samples" in p for p in out["group_profiles"].values())


def test_recommendation_is_requested_separately_and_keeps_actual_group_bindings():
    from ecodata.desktop.station_recommendation import grouped_proposals
    profiles = {"dry":{"count":12},"wet":{"count":18}}
    task = dict(id="daily",group_profiles=profiles,executable_components={
        "time_matching":{"exact":"exact"},"correction":{"offset":"offset","ratio":"ratio"}})
    calls=[]
    def send(phase, payload):
        local, = payload["tasks"]
        label = local["requested_group"]
        assert list(local["group_profiles"]) == [label]
        calls.append(label)
        ids = ["offset"] if label == "dry" else ["ratio","offset"]
        return {"proposals":[dict(task="daily",time_matching="exact",correction=c) for c in ids]}
    state={"daily":{}}
    options=grouped_proposals({},[task],state,send,None,None,{})["daily"]
    assert calls == ["dry","wet"]
    assert {o["correction"]:o["proposed_groups"] for o in options} == {"ratio":["wet"],"offset":["dry","wet"]}
    assert state["daily"]["regime_candidates"] == options



def test_regime_classification_can_request_spatial_evidence_before_proposing_groups():
    from ecodata.desktop import recommendations, service

    task = dict(id='fusion', context=dict(fields=['D1.F1']))
    features = pd.DataFrame({'background': np.tile(np.arange(8), 10),
                             'latitude': np.tile(np.arange(8), 10)})
    request = dict(task='fusion', kind='numeric_samples', target='D1.F1', sample_profile='spatial_variation')
    evidence = dict(status='available', sample_profile='spatial_variation',
                    sample_groups=[dict(relationship='same_time_different_locations', samples=[1.5, 4.5])])
    calls = []

    def send(phase, payload):
        calls.append(phase)
        if phase == 'classify_inputs':
            assert payload['spatial_development_evidence'] == [evidence]
            assert b'spatial_variation' in service.preview(payload).body
            return dict(evidence_requests=[request])
        assert payload['recommendation_evidence'] == [evidence]
        assert not payload.get('can_request_recommendation_evidence')
        return dict(groups=[dict(name='north', when=dict(feature='latitude', op='>', threshold=3))])

    def supplement(requests):
        assert requests == [request]
        return [evidence]

    result = recommendations.classify_development_sample(features, np.repeat(np.arange(10), 8),
        task, send, request_evidence=supplement, spatial_evidence=lambda: [evidence])
    assert calls == ['classify_inputs', 'classify_inputs_evidence']
    assert result['classification']['condition']['feature'] == 'latitude'
