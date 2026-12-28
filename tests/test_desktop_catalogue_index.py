import hashlib
import json

import pytest

from ecodata.desktop import catalogue_index, deepseek_transport, recommendations, service
from ecodata.desktop.station_recommendation import grouped_proposals


def payload(request):
    return json.loads(json.loads(request.body)["messages"][1]["content"])


def test_catalogue_snapshot_and_lookup_cover_every_registered_id():
    full = recommendations.shared_algorithm_catalogue()
    request = service.preview(dict(stage="station_proposal", tasks=[]))
    body = payload(request)
    assert list(full) == list(body["shared_algorithm_catalogue"])
    assert service.recommendation_catalogue_counts(body) == service.recommendation_catalogue_counts(
        dict(shared_algorithm_catalogue=full))
    saved = json.loads(request.catalogue_snapshot)
    for key, entry in body["shared_algorithm_catalogue"].items():
        for field in ("input_ports", "output_port", "parent_bindings", "sample_requirements", "input_contract"):
            if saved[key].get(field):
                assert body["contract_definitions"][entry[field]] == saved[key][field]
    expanded = catalogue_index.expand(request.body, request.catalogue_snapshot, list(full))
    assert json.loads(json.loads(expanded)["messages"][1]["content"])["shared_algorithm_catalogue"] == saved
    assert len(expanded) + json.loads(expanded)["max_tokens"] + service.DEEPSEEK_CHAT_OVERHEAD < service.DEEPSEEK_CONTEXT_LIMIT
    for ids in ([], ["unknown"], "all"):
        with pytest.raises(ValueError):
            catalogue_index.expand(request.body, request.catalogue_snapshot, ids)
    with pytest.raises(ValueError):
        catalogue_index.expand(request.body, "{}", list(full))


def test_lookup_sends_only_requested_details_and_preserves_private_evidence(monkeypatch):
    seen, receipts = [], []
    wanted = "bias.xsdba_eqm"
    def fetch(req, opener, stage, digest, progress):
        assert hashlib.sha256(req.data).hexdigest() == digest
        assert b"SECRET_TEST_LABEL" not in req.data
        seen.append(json.loads(json.loads(req.data)["messages"][1]["content"]))
        output = dict(catalogue_request=[wanted]) if len(seen) == 1 else dict(proposals=[])
        return dict(id=str(len(seen)), choices=[dict(message=dict(content=json.dumps(output)))])
    monkeypatch.setattr(deepseek_transport, "fetch", fetch)
    request = service.preview(dict(stage="station_proposal",tasks=[dict(id="t",allowed_recipes=["SECRET_TEST_LABEL"])]))
    assert service.send(request, request.digest, api_key="dummy", on_receipt=receipts.append) == dict(proposals=[])
    assert len(receipts) == len(seen) == 2
    first, second = (s["shared_algorithm_catalogue"] for s in seen)
    assert first.keys() == second.keys()
    assert [k for k in first if first[k] != second[k]] == [wanted]
    assert second[wanted]["parameter_json_schema"]


def test_bayesian_revision_preserves_failure_and_deduplicates_only_exact_repeats():
    config = dict(graph={"nodes":[{"id":"n","algorithm":"bias.xsdba_eqm"}]})
    evidence = dict(failed=7, failure_rules=["bad"], cohorts=[dict(label="previous", failed=4)])
    other = dict(configuration={"id":"another"},formal_review={"failed":2})
    history = [other,dict(configuration=config,formal_review=evidence,before=1,after=2)]
    packet = payload(service.preview(dict(stage="bayesian_revision",previous_configuration=config,
        previous_development_trials=history,bias_evidence=evidence,current_development={"failed":3})))
    earlier, recent = packet["previous_development_trials"]
    assert earlier == other
    assert packet[recent["configuration"]["same_as"]] == config
    assert packet[recent["formal_review"]["same_as"]] == evidence
    assert (recent["before"], recent["after"]) == (1,2)
    assert packet["current_development"] == {"failed":3}
    assert history[1]["configuration"] == config


@pytest.mark.parametrize("missing", [False, True])
def test_shared_group_context_never_reuses_a_different_groups_reply(missing):
    task = dict(id="t", graph_protocol={"source_count":1}, group_profiles={"dry":{"count":5},"wet":{"count":7}},
                executable_components={"time_matching":{"exact":"exact"},"correction":{"offset":"offset","ratio":"ratio"}})
    calls = []
    def reply(methods):
        return dict(proposals=[dict(task="t", time_matching="exact", correction=m) for m in methods])
    def send(phase, data):
        calls.append(phase)
        if phase == "proposal_groups:t":
            assert data["proposal_groups"] == ["dry","wet"]
            assert data["tasks"] == [task]
            groups = {"dry":reply(["offset"])}
            if not missing:
                groups["wet"] = reply(["ratio","offset"])
            return dict(group_replies=groups)
        assert data["tasks"][0]["requested_group"] == "wet"
        return reply(["ratio","offset"])
    state = {"t":{}}
    result = grouped_proposals(dict(stage="station_proposal"),[task],state,send,None,None,{})["t"]
    assert len(calls) == 1 + int(missing)
    assert {o["correction"]:o["proposed_groups"] for o in result} == {"offset":["dry","wet"],"ratio":["wet"]}
    assert state["t"]["regime_candidates"] == result


def test_batch_reviews_and_station_trials_use_each_groups_own_reply(tmp_path, monkeypatch):
    from test_desktop_station_recommendation import station_input
    from ecodata.desktop import station_grid, station_recommendation as station
    scan, _, decisions, plan, gated = station_input(tmp_path, withheld=25)
    profiles = {"dry":{"count":3}, "wet":{"count":5}}
    # This test exercises the explicit batch protocol. Automatic station
    # requests must start without profiles, even when a key is available.
    original = station.training_evidence
    def with_profiles(*args):
        result = original(*args)
        assert "group_profiles" not in result
        return dict(result, classification={"node_id":"input"}, group_profiles=profiles)
    monkeypatch.setattr(station, "training_evidence", with_profiles)
    def unexpected(*args, **kwargs):
        raise AssertionError("station proposal requested a partition before uniform review")
    monkeypatch.setattr(recommendations, "classify_development_sample", unexpected)
    phases = []
    def fetch(req, opener, stage, digest, progress):
        data = json.loads(json.loads(req.data)["messages"][1]["content"])
        phases.append(stage)
        if stage == "bayesian_revision":
            output = dict(recipe=None)
        else:
            task, = data["tasks"]
            tid = task["id"]
            if stage == "station_proposal":
                assert data["proposal_groups"] == ["dry","wet"]
                assert task["group_profiles"] == profiles
                ids = task["first_round_catalogue"]["algorithm_ids"]
                def group(label, method):
                    review = dict(ids=ids, decision="shortlist", reason="Review all suitable time and correction ports for "+label)
                    return dict(proposals=[dict(task=tid,time_matching=next(iter(task["time_matching_rules"])),
                                correction=method)], task_algorithm_reviews={tid:[review]})
                output = dict(group_replies=dict(dry=group("dry",station_grid.BIAS),wet=group("wet",station.RATIO)))
            else:
                winner = next(t["recipe"] for t in task["development_trials"] if station_grid.BIAS in t["steps"])
                output = dict(recommendations=[dict(task=tid,recipe=winner,reason="lower error")])
        return dict(id="test",choices=[dict(message=dict(content=json.dumps(output)))])
    monkeypatch.setattr(deepseek_transport, "fetch", fetch)
    rows, receipt = recommendations.recommend_plan(plan,decisions,scan=scan,gated=gated,api_key="test-only")
    assert phases.count("station_proposal") == 1
    assert receipt["status"] == "COMPLETED"
    for label in profiles:
        assert receipt["catalogue_reviews"]["proposal:C1:fusion:"+label]["C1:fusion"]["met"]
    assert rows[0]["station_report"]["status"] == "checked"
