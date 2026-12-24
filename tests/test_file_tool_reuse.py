"""Only duplicate outbound tool replies may be replaced by a reference."""
import json

from ecodata.desktop import discovery, file_agent, service


def inspect_repeatedly(tmp_path, monkeypatch, offsets):
    report = tmp_path / "README.md"
    report.write_text("# Engineering setup\n" + "Use UTC for daily rainfall.\n" * 40, encoding="utf8")
    scan, _ = file_agent.scan_index(tmp_path)
    summary, _ = discovery.discover(scan, "data_only")
    outgoing = []

    def send(request, *args, **kwargs):
        if request.stage == 'file_classification':
            return dict(classifications=[dict(file='F1', kind='uncertain')])
        return dict(decisions=[], questions=[])

    def turn(messages, *args):
        replies = [m for m in messages if m['role'] == 'tool']
        if len(replies) == len(offsets):
            outgoing.extend(replies)
            return dict(role='assistant', content='{"summary":"checked"}'), {}
        n = len(replies)
        arguments = json.dumps(dict(path=report.name, offset=offsets[n]))
        call = dict(id=f'call-{n}', function=dict(name='read_text', arguments=arguments))
        return dict(role='assistant', tool_calls=[call]), {}

    monkeypatch.setattr(service, 'send', send)
    monkeypatch.setattr(service, 'tool_turn', turn)
    *_, full = file_agent.run(scan, summary, {}, False, 'offline', lambda _: None, lambda _: None)
    audit = full['file_agent_audit']
    results = [row['result'] for row in audit['transcript'] if 'result' in row]
    assert [row['tool_call_id'] for row in outgoing] == [f'call-{i}' for i in range(len(offsets))]
    return [json.loads(row['content']) for row in outgoing], results, audit


def test_reference_keeps_first_evidence_and_full_local_audit(tmp_path, monkeypatch):
    outgoing, results, audit = inspect_repeatedly(tmp_path, monkeypatch, [0, 0, 0])
    assert 'Use UTC' in outgoing[0]['result']['text']
    assert results == [outgoing[0]] * 3
    assert audit['timing']['cache_hits'] == 2
    for repeat in outgoing[1:]:
        assert repeat['same_result_as_tool_call_id'] == 'call-0'
        assert 'result' not in repeat


def test_different_pages_changed_content_errors_and_small_replies_stay_complete(tmp_path, monkeypatch):
    page = dict(ok=True, result='x' * 500)
    error = dict(ok=False, error='e' * 500)
    small = dict(ok=True, result='s')
    sequence = iter([page, page, dict(ok=True, result='y' * 500), error, error, small, small])
    original = file_agent.FileTools.call

    def replay(self, name, arguments):
        if self.request_stage == 'file_tools' and name == 'read_text':
            return next(sequence)
        return original(self, name, arguments)

    monkeypatch.setattr(file_agent.FileTools, 'call', replay)
    outgoing, results, _ = inspect_repeatedly(tmp_path, monkeypatch, [0, 1, 0, 0, 0, 0, 0])
    assert outgoing == results
