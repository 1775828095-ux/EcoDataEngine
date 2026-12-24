import io
import json
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, mock_open

import pytest

from ecodata.desktop import deepseek_transport as transport


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    monkeypatch.delenv("ECODATA_DS_MAX_CALLS", raising=False)
    monkeypatch.delenv("ECODATA_DS_USAGE_LOG", raising=False)
    monkeypatch.setattr(transport, "_calls", 0)
    monkeypatch.setattr(transport, "record_failure", Mock())


def fetch(opener, stage="decision"):
    return transport.fetch(object(), opener, stage, "private digest", lambda _: None)


@pytest.mark.parametrize("cap", ["0", "-1", "1.5", "invalid", ""])
def test_disabled_or_invalid_cap_blocks_before_open(monkeypatch, cap):
    monkeypatch.setenv("ECODATA_DS_MAX_CALLS", cap)
    opener = Mock()
    with pytest.raises(transport.CallBudgetExceeded, match="ECODATA_DS_MAX_CALLS"):
        fetch(opener, "file_tools")
    opener.open.assert_not_called()


def test_retry_and_tool_share_budget_and_log_only_counts(monkeypatch):
    monkeypatch.setenv("ECODATA_DS_MAX_CALLS", "2")
    monkeypatch.setenv("ECODATA_DS_USAGE_LOG", "local.jsonl")
    log = mock_open()
    monkeypatch.setattr(transport.Path, "open", log)
    pause = Mock()
    monkeypatch.setattr(transport.time, "sleep", pause)
    opener = Mock()
    usage = dict(prompt_tokens=8, completion_tokens=3, total_tokens=11,
                 prompt_cache_hit_tokens=6, prompt_cache_miss_tokens=2)
    reply = dict(content="private sample", usage=dict(usage, trace="private"))
    opener.open.side_effect = [TimeoutError(), io.BytesIO(json.dumps(reply).encode())]
    assert fetch(opener, "file_tools") == reply
    with pytest.raises(transport.CallBudgetExceeded, match="调用上限"):
        fetch(opener)
    assert opener.open.call_count == 2
    pause.assert_called_once()
    assert [json.loads(c.args[0]) for c in log().write.call_args_list] == [
        dict(stage="file_tools", call=1, usage={}),
        dict(stage="file_tools", call=2, usage=usage),
    ]


def test_exhaustion_does_not_schedule_retry(monkeypatch):
    monkeypatch.setenv("ECODATA_DS_MAX_CALLS", "1")
    pause = Mock()
    monkeypatch.setattr(transport.time, "sleep", pause)
    opener = Mock()
    opener.open.side_effect = TimeoutError()
    with pytest.raises(transport.CallBudgetExceeded, match="调用上限"):
        fetch(opener)
    opener.open.assert_called_once()
    pause.assert_not_called()


def test_budget_stop_is_not_a_group_failure_or_local_fallback(monkeypatch):
    from ecodata.desktop.station_recommendation import grouped_proposals
    monkeypatch.setenv("ECODATA_DS_MAX_CALLS", "0")
    opener = Mock()
    task = dict(id="t", graph_protocol={"source_count": 2}, group_profiles={"dry": {}, "wet": {}})
    send = Mock(side_effect=lambda *args: fetch(opener, "station_proposal"))
    state, rejected = {"t": {}}, {}
    with pytest.raises(transport.CallBudgetExceeded):
        grouped_proposals(dict(stage="station_proposal"), [task], state, send, None, None, rejected)
    send.assert_called_once()
    opener.open.assert_not_called()
    assert state == {"t": {}} and not rejected


def test_log_failure_keeps_success_without_retry(monkeypatch):
    monkeypatch.setenv("ECODATA_DS_USAGE_LOG", "unwritable.jsonl")
    monkeypatch.setattr(transport.Path, "open", Mock(side_effect=PermissionError()))
    opener = Mock()
    opener.open.return_value = io.BytesIO(b'{"usage":{"total_tokens":9}}')
    assert fetch(opener)["usage"]["total_tokens"] == 9
    opener.open.assert_called_once()


def test_parallel_calls_obey_one_process_limit(monkeypatch):
    monkeypatch.setenv("ECODATA_DS_MAX_CALLS", "3")
    opener = Mock()
    opener.open.side_effect = lambda *a, **kw: io.BytesIO(b'{"ok":true}')

    def run(_):
        try:
            return fetch(opener)["ok"]
        except transport.CallBudgetExceeded as exc:
            assert "调用上限" in str(exc)
            return False

    with ThreadPoolExecutor(max_workers=6) as pool:
        assert sum(pool.map(run, range(12))) == 3
    assert opener.open.call_count == 3
