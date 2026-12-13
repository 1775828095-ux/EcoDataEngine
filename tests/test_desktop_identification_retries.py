"""Offline transport faults, with the desktop's actual request and release logic."""
import json

import pytest

from ecodata.desktop import catalog_decision, deepseek_transport, service
from test_desktop_simple_flow import window


def catalogue():
    return dict(stage="decision", catalog_first=True, target_model={"id": "cmaq"},
                sources=[dict(id=f"D{i}", fields=[dict(id=f"D{i}.F1")]) for i in range(1, 5)],
                shared_algorithm_catalogue={"a": {"executable": True}, "b": {"executable": False}})


def response(output=None):
    # Truncated responses must not be parsed, even if the prefix looks valid.
    message = dict(content=json.dumps(output or {"decisions": [{"action": "reject"}]}))
    return dict(choices=[dict(finish_reason="length" if output is None else "stop", message=message)])


def test_decision_retries_only_truncated_part_and_preserves_cross_source_groups(monkeypatch):
    source = catalogue()
    calls, receipts, failures = [], [], []
    group = dict(fields=["D4.F1", "D1.F1", "D3.F1"], action="fusion")
    def fetch(request, *args, **kwargs):
        body = json.loads(request.data)
        assert body["max_tokens"] == 32768
        data = json.loads(body["messages"][1]["content"])
        assert data["sources"] == source["sources"]
        assert data["shared_algorithm_catalogue"] == source["shared_algorithm_catalogue"]
        focus = data.get("decision_focus", [])
        calls.append(focus)
        if not focus or focus == ["D3.F1", "D4.F1"]:
            return response()
        return response(dict(decisions=[group, dict(fields=["unknown"], action="direct")],
                             field_uses=[dict(field=fid) for fid in focus]))
    monkeypatch.setattr(deepseek_transport, "fetch", fetch)
    answer = catalog_decision.send_fields(service.preview(source), False, "test", lambda _: None,
                                          lambda: None, receipts.append, failures)
    assert calls == [[], ["D1.F1", "D2.F1"], ["D3.F1", "D4.F1"], ["D3.F1"], ["D4.F1"]]
    assert answer["decisions"] == [group]
    assert len(answer["field_uses"]) == 4 and not failures
    assert [r["finish_reason"] for r in receipts] == ["length","stop","length","stop","stop"]


def test_sample_followup_uses_same_authorized_evidence(monkeypatch):
    checks, sent, failures = [], [], []
    def sample(fid):
        checks.append(fid)
        return dict(status="checked", perturbed_samples=[2.2])
    def fetch(request, *args, **kwargs):
        data = json.loads(json.loads(request.data)["messages"][1]["content"])
        sent.append(data["local_check_results"])
        return response() if len(sent) == 1 else response(dict(decisions=[], questions=[]))
    monkeypatch.setattr(deepseek_transport, "fetch", fetch)
    answer = catalog_decision.answer_single_field_questions(
        catalogue(), {"D1.F1"}, dict(questions=[dict(fields=["D1.F1"],check="numeric_samples")]),
        sample, False, "test", lambda _: None, lambda: None, lambda _: None, failures)
    assert checks == ["D1.F1"] and sent == [sent[0]] * 3 and not failures
    assert answer["field_checks"][0]["perturbed_samples"] == [2.2]


def test_partial_recovery_keeps_good_batch_and_never_caches_partial(monkeypatch):
    draft = service.preview(catalogue())
    reply = dict(api_receipts=[], failures=[], reused_batches=0)
    cache = {}
    def fetch(request, *args, **kwargs):
        data = json.loads(json.loads(request.data)["messages"][1]["content"])
        if "D1.F1" in data.get("decision_focus", []):
            return response(dict(decisions=[dict(fields=["D1.F1", "D4.F1"],action="fusion")]))
        return response()
    monkeypatch.setattr(deepseek_transport,"fetch",fetch)
    answers = catalog_decision.read_catalogue(catalog_decision.prepare(catalogue()), cache,
        False, "test", lambda _: None, lambda _: None, lambda: None, reply)
    assert answers[0][1]["decisions"][0]["fields"] == ["D1.F1","D4.F1"]
    assert [row["ids"] for row in reply["failures"]] == [["D3.F1"], ["D4.F1"]]
    assert draft.digest not in cache and not cache


def test_retry_exhaustion_does_not_trigger_input_size_repacking(monkeypatch):
    monkeypatch.setattr(deepseek_transport, "fetch", lambda *a, **k: response())
    reply = dict(api_receipts=[], failures=[], reused_batches=0)
    answers = catalog_decision.read_catalogue(catalog_decision.prepare(catalogue()), {},
        False, "test", lambda _: None, lambda _: None, lambda: None, reply)
    assert not answers and len(reply["api_receipts"]) == 7
    assert "分批重试" in reply["failures"][0]["reason"]


def test_changed_inputs_cancel_before_retry(monkeypatch):
    calls = []
    def current():
        if calls:
            raise ValueError("原文件已变化")
    def fetch(*args, **kwargs):
        calls.append(1)
        return response()
    monkeypatch.setattr(deepseek_transport,"fetch",fetch)
    with pytest.raises(ValueError,match="原文件已变化"):
        catalog_decision.send_fields(service.preview(catalogue()), False, "test", lambda _: None,
                                     current, lambda _: None, [])
    assert calls == [1]


def test_classification_splits_and_discarded_tool_call_never_runs(tmp_path, monkeypatch):
    from ecodata.desktop import file_agent, discovery
    root = tmp_path / "tables"
    root.mkdir()
    for name in ("a.csv", "b.csv"):
        (root / name).write_text("date,rain\n2020-01-01,3\n2020-01-02,4\n")
    scan, _ = file_agent.scan_index(root, model="data_only")
    summary, _ = discovery.discover(scan, "data_only")
    groups, tool_requests = [], []

    def fetch(req, opener, stage, *args, **kwargs):
        body = json.loads(req.data)
        if stage == "file_classification":
            files = json.loads(body["messages"][1]["content"])["files"]
            groups.append(len(files))
            return response() if len(files) > 1 else response(dict(
                classifications=[dict(file=files[0]["id"], kind="data")]))
        if stage == "file_tools":
            tool_requests.append(body)
            if len(tool_requests) == 1:
                return dict(choices=[dict(finish_reason="length", message=dict(
                    tool_calls=[dict(id="bad", function=dict(name="read_text", arguments='{"path":"a.csv"}'))]))])
            return response(dict(summary="unverified"))
        return response(dict(decisions=[], questions=[]))
    monkeypatch.setattr(deepseek_transport, "fetch", fetch)
    reply, *_, full = file_agent.run(scan, summary, {}, False, "test", lambda _: None, lambda _: None)
    assert not reply["failures"] and groups == [2, 1, 1]
    assert len(tool_requests) == 2 and "截断" in tool_requests[-1]["messages"][-1]["content"]
    # Independent minimum-pair verification still reads the two headers.
    assert [e["tool"] for e in full["file_agent_audit"]["events"]] == ["read_header", "read_header"]


def test_online_exhaustion_visible_and_archived_once(window, tmp_path, monkeypatch):
    source = tmp_path / "input.csv"
    source.write_text("date,rain\n2020-01-01,3\n2020-01-02,4\n")
    records = []
    def fake_fetch(req, opener, stage, *args, **kwargs):
        if stage == "file_classification":
            return response(dict(classifications=[dict(file="F1", kind="data")]))
        assert stage == "decision"
        return response()
    turns = iter([dict(role="assistant",tool_calls=[dict(id="read", function=dict(
        name="read_header", arguments=json.dumps(dict(path=""))))]),dict(role="assistant",content="{}")])
    monkeypatch.setattr(deepseek_transport,"fetch",fake_fetch)
    monkeypatch.setattr(service,"tool_turn",lambda *args: (next(turns),{}))
    monkeypatch.setattr(window,"archive_experiment",lambda result,model,error:records.append((result,model,error)))
    monkeypatch.setattr(window,"original_background_ready",lambda:True)
    monkeypatch.setattr(window,"effective_api_key",lambda:"test")
    def sync(fn,finish,*,feedback=None):
        finish(fn(lambda _:None,feedback) if feedback else fn(lambda _:None))
    monkeypatch.setattr(window,"work",sync)
    window.set_decision_model("cmaq")
    window.path.setText(str(source))
    window.start_workflow()
    window.batch_timer.stop()
    window.prepare_edited_batches()
    assert len(records)==1
    assert records[0][:2] == ({"mode":"file_identification", "stage":"decision"}, "cmaq")
    assert "输出长度上限" in window.recommendation_status.text()
    assert "工程" in window.recommendation_status.text() and window.search_button.isEnabled()
    assert window.scan["file_agent_audit"]["status"] == "LOCAL_FALLBACK"
    assert not window.recommendation_rows
