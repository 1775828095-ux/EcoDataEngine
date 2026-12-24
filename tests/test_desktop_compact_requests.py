import json

import pytest

from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.registered_graph import catalogue
from ecodata.desktop import service


def payload(body):
    return json.loads(json.loads(body)["messages"][1]["content"])


def restore_catalogue(data, field):
    return {k: {f: data["contract_definitions"][v["$ref"]]
                if isinstance(v, dict) and set(v) == {"$ref"} else v for f, v in row.items()}
            for k, row in data[field].items()}


def test_registered_graph_preserves_every_field_without_an_extra_lookup():
    registry = catalogue(platform_registry())
    request = service.preview(dict(stage="registered_graph", algorithms=registry))
    first = payload(request.body)
    full = json.loads(request.summary)["algorithms"]
    assert registry.keys() <= first["algorithms"].keys() == full.keys()
    assert "shared_algorithm_catalogue" not in first
    assert len(request.body) < len(json.dumps(full, ensure_ascii=False).encode())
    assert restore_catalogue(first, "algorithms") == full
    assert not request.catalogue_snapshot
    assert "catalogue_request" not in json.loads(request.body)["messages"][0]["content"]


@pytest.mark.parametrize("stage", ["wrf_station_gap_recommendation", "plan", "algorithm", "station_proposal"])
def test_same_catalogue_prefix_across_different_tasks(stage):
    a, b = [service.preview(dict(stage=stage, tasks=[dict(id=name)])) for name in ("A", "B")]
    assert a.digest != b.digest
    if stage != "station_proposal":
        assert not a.catalogue_snapshot
        assert restore_catalogue(payload(a.body), "shared_algorithm_catalogue") == json.loads(a.summary)["shared_algorithm_catalogue"]
    assert list(payload(a.body))[:2] == ["shared_algorithm_catalogue", "contract_definitions"]
    first, second = [json.loads(r.body)["messages"][1]["content"] for r in (a, b)]
    assert first.split('"tasks":')[0] == second.split('"tasks":')[0]


def test_evidence_compaction_preserves_local_results_and_separate_task_data():
    audit = [dict(id=key, status="conditional", reasons=[why]) for key, why in
             (("A", "x"), ("C", "x"), ("B", "y"))]
    trials = [dict(recipe=str(i), blocked_comparison=dict(score=n, evidence="x"*300))
              for i, n in enumerate([1, 2, 1])]
    tasks = [dict(id=name, graph_protocol=dict(registry_port_audit=audit), development_trials=trials)
             for name in ("T1", "T2")]
    original = json.dumps(tasks)
    request = service.preview(dict(stage="recommendation", station_trial_selection=True, tasks=tasks))
    assert json.dumps(tasks) == original
    assert json.loads(request.summary)["tasks"] == tasks
    for task in payload(request.body)["tasks"]:
        checks = task["graph_protocol"]["registry_port_audit"]
        assert [(r["ids"], r["reasons"]) for r in checks] == [(["A", "C"], ["x"]), (["B"], ["y"])]
        assert task["development_trials"][:2] == trials[:2]
        assert task["development_trials"][2]["blocked_comparison"] == {"same_as": "development_trials[0].blocked_comparison"}
