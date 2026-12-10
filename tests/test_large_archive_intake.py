"""Audited desktop metadata access: no whole-leaf extraction, no guessed bindings."""
import io
import json
import subprocess
import tarfile
import zipfile

import pytest

from ecodata.desktop import file_agent, file_cards, file_tools


def archive(path, items):
    if path.suffix == '.zip':
        with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as container:
            for name, data in items:
                container.writestr(name, data)
    else:
        with tarfile.open(path, 'w:gz') as container:
            for name, data in items:
                item = tarfile.TarInfo(name)
                item.size = len(data)
                container.addfile(item, io.BytesIO(data))


@pytest.mark.parametrize('suffix', ['.zip', '.tar.gz'])
def test_weather_header_and_text_windows_stream_without_staging(tmp_path, monkeypatch, suffix):
    path = tmp_path / ('weather' + suffix)
    body = b'TIME,RAIN\n' + b'1234,55\n' * 10000
    text = b'control=abc\n' + b' ' * 17000 + b'component=station\n'
    archive(path, [('weather.pcp', body), ('file.cio', text)])
    monkeypatch.setattr(file_tools, 'materialize_member', lambda *a: pytest.fail('whole-leaf staging'))
    header = file_tools.inspect(path, 'read_header', dict(path='weather.pcp'))
    assert header['row']['bytes'] == len(body)
    assert '1234' not in str(header)
    control = file_tools.inspect(path, 'read_header', dict(path='file.cio'))
    assert 'document' not in control  # a partial prefix is never a full control file
    first = file_tools.inspect(path, 'read_text', dict(path='file.cio'))
    tail = file_tools.inspect(path, 'read_text', dict(path='file.cio', offset=first['next_offset']))
    assert (first['text'] + tail['text']).encode() == text
    assert tail['next_offset'] is None and first['document']['total_bytes'] == len(text)


def test_directory_only_enriches_current_page(tmp_path, monkeypatch):
    root = tmp_path / 'many.zip'
    archive(root, [(f'{i}.dat', b'') for i in range(350)])
    described = []
    original = file_cards.describe
    def traced(name, size, *args):
        described.append(name)
        return original(name, size, *args)
    monkeypatch.setattr(file_cards, 'describe', traced)
    result = file_tools.inspect(root, 'list_directory', dict(path='', offset=300))
    assert result['total'] == 350 and result['next_offset'] is None
    assert described == [f'{i}.dat' for i in range(300, 350)]


def test_torn_nested_cache_is_rebuilt_without_replacing_original(tmp_path):
    cache = tmp_path / 'cache'
    nested = tmp_path / 'inner.zip'
    archive(nested, [('file.cio', b'config=weather')])
    root = tmp_path / 'outer.zip'
    archive(root, [('inner.zip', nested.read_bytes())])
    original = root.read_bytes()
    for attempt in range(2):
        result = file_tools.inspect(root, 'read_text', dict(path='inner.zip!/file.cio'), cache)
        assert result['text'] == 'config=weather'
        if attempt == 0:
            next(cache.glob('*.zip')).write_bytes(b'partial')
    assert root.read_bytes() == original and not list(cache.glob('staging-*'))


def test_failed_member_does_not_poison_other_file_or_retry(tmp_path, monkeypatch):
    root = tmp_path / 'pack.zip'
    archive(root, [('first.cio', b'control=first'), ('second.cio', b'control=second')])
    original = subprocess.run
    def fail_once(*args, **kwargs):
        monkeypatch.setattr(subprocess, 'run', original)
        raise subprocess.TimeoutExpired('read_header', 120)
    tools = file_agent.FileTools(root)
    try:
        monkeypatch.setattr(subprocess, 'run', fail_once)
        assert not tools.call('read_header', dict(path='first.cio'))['ok']
        assert tools.call('read_header', dict(path='second.cio'))['ok']
        assert tools.call('read_header', dict(path='first.cio'))['ok']
        assert [event['ok'] for event in tools.events] == [False, True, True]
    finally:
        tools.close()


def test_large_inventory_classification_is_bounded_without_assigning_deferred_roles():
    from ecodata.desktop.file_cards import classification_sample, CLASSIFICATION_LIMIT
    files = [dict(id=f'F{i}', format='txt', structure_hint='extension', columns=None)
             for i in range(5000)]
    files += [dict(id='F5000', format='nc', structure_hint='file_signature', columns=None)]
    seen = classification_sample(files)
    assert len(seen) == CLASSIFICATION_LIMIT and files[-1] in seen
    assert len({file['id'] for file in seen}) == len(seen)
    assert len(files) == 5001 and all('kind' not in file for file in files)


@pytest.mark.parametrize('second', [False, True])
def test_explicit_file_sidecar_never_donates_to_wrong_resource(tmp_path, second):
    from contextlib import ExitStack
    from types import SimpleNamespace
    from ecodata.models.project_binding import ProjectFiles
    from ecodata.core.recovery import documents
    root = tmp_path / 'evidence.zip'
    def doc(**refs):
        return json.dumps(dict(**refs, variables=dict(rain=dict(units='mm')))).encode()
    archive(root, [('one.nc', b''), ('own.json', doc(file='one.nc')), ('other.json', doc(file='two.nc')),
                   ('broken.json', doc(file=5)), ('conflict.json', doc(resource='two.nc', file='one.nc'))]
                 + ([('two.nc', b'')] if second else []))
    with ExitStack() as stack:
        files = ProjectFiles([SimpleNamespace(name=root.name, path=root)],stack)
        assert [d['source'] for d in documents(files, 'one.nc')] == ['own.json']
        if second:
            assert [d['source'] for d in documents(files, 'two.nc')] == ['other.json']


def test_all_classification_batches_failed_can_still_inspect_real_members(tmp_path, monkeypatch):
    from ecodata.desktop import discovery, service
    from ecodata.desktop.three_phase import run
    root = tmp_path / 'pack.zip'
    archive(root, [('file.cio', b'control=weather')])
    scan, _ = file_agent.scan_index(root)
    summary, _ = discovery.discover(scan, 'swat_plus')
    def provider(request, *args, **kwargs):
        if request.stage == 'file_classification':
            raise OSError('injected classifier outage')
        return dict(decisions=[], questions=[])
    def turn(messages, *args):
        if len(messages) == 2:
            payload = json.loads(messages[1]['content'])
            assert payload['classification_scope']['failed_batches'] == 1
            assert payload['file_types']['entries'][0]['kind'] == 'uncertain'
            return dict(role='assistant', tool_calls=[dict(id='read', function=dict(
                name='read_text', arguments=json.dumps(dict(path='file.cio'))))]), {}
        assert json.loads(messages[-1]['content'])['ok']
        return dict(role='assistant', content='{"summary":"Read control"}'), {}
    monkeypatch.setattr(service, 'send', provider)
    monkeypatch.setattr(service, 'tool_turn', turn)
    reply, *_, full = run(scan, summary, {}, False, 'test-only', lambda _: None, lambda _: None)
    assert reply['failures'][0]['reason'] == 'injected classifier outage'
    assert full['file_agent_audit']['inspected_files'] == 1
    assert full['file_agent_audit']['classification_scope']['returned'] == 0


def test_desktop_recovery_honors_file_sidecar_with_uninspected_peer():
    import xarray as xr
    from ecodata.core.recovery import scan_dataset, session
    scan = dict(rows=[dict(name='A.nc',format='NetCDF')],
                directory_members={'B.nc': dict(path='B.nc')},
                engineering_docs=[('ok.json', json.dumps(dict(file='A.nc', variables={'v':{'units':'K'}}))),
                                  ('other.json', json.dumps(dict(file='B.nc', variables={'v':{'units':'mm'}}))),
                                  ('unbound.json', json.dumps(dict(variables={'v':{'units':'mm'}})))])
    ds = xr.Dataset({'v':('time',[1.,2.])})
    with session():
        result, _ = scan_dataset(scan, 0, ds)
    assert result.v.attrs['units'] == 'K' and 'units' not in ds.v.attrs


def test_recognize_native_weather_header_without_returning_measurements(tmp_path):
    root = tmp_path / 'native.zip'
    meta = b'user comment\nnbyr tstep lat lon elev\n5 0 41 -88 300\n'
    archive(root, [('station.tem', meta + b'2020 1 23.25 10.51\n'),
                   ('wrong.tmp', meta.replace(b'5 0', b'5 9') + b'2020 1 23.25 10.51\n')])
    with pytest.raises(ValueError, match='read_header'):
        file_tools.inspect(root, 'read_text', dict(path='station.tem'))
    valid = file_tools.inspect(root, 'read_header', dict(path='station.tem'))
    assert valid['header_lines'] == ['nbyr tstep lat lon elev']
    assert valid['row']['fields'] == [] and '23.25' not in str(valid)
    assert file_tools.inspect(root, 'read_header', dict(path='wrong.tmp'))['header_lines'] == []
