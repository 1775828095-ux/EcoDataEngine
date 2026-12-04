import io
import json
from pathlib import Path
import zipfile

import pytest

from ecodata.desktop import service
from test_desktop_simple_flow import window


def archive_bytes(name, content):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w') as archive:
        archive.writestr(name, content)
    return stream.getvalue()


def selected():
    return dict(files=[('component.dat', b'product')], local={'artifacts': []},
                original_report=[], search=None, source_formats=[], target_format='native')


@pytest.mark.parametrize('kind', ['not_zip', 'empty', 'bad_crc'])
def test_damaged_native_source_cannot_replace_existing_download(tmp_path, kind):
    source, saved = tmp_path/'input.zip', tmp_path/'saved.zip'
    raw = archive_bytes('field', b'0123456789')
    bad = {'not_zip': raw[:19], 'bad_crc': raw.replace(b'0123456789', b'0123456799')}
    if kind == 'empty':
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, 'w'):
            pass
        bad[kind] = stream.getvalue()
    source.write_bytes(bad[kind])
    saved.write_bytes(raw)
    with pytest.raises((ValueError, zipfile.BadZipFile)):
        service.export_original_zip(dict(original_archive=source, manifest={}), saved, None)
    assert saved.read_bytes() == raw and source.read_bytes() == bad[kind]
    assert set(tmp_path.iterdir()) == {source,saved}


@pytest.mark.parametrize('entry, attachment', [
    ('original','research_archive'),('selected','research_archive'),('selected','component_archive')])
def test_damaged_attachment_cannot_be_hidden_inside_valid_download(tmp_path, entry, attachment):
    broken = tmp_path/'broken.zip'
    broken.write_bytes(archive_bytes('field', b'0123456789').replace(b'0123456789', b'0123456799'))
    saved = tmp_path/'saved.zip'
    saved.write_bytes(b'previous download')
    base = tmp_path/'original.zip'
    base.write_bytes(archive_bytes('field.dat', b'valid'))
    result = dict(original_archive=base, manifest={}) if entry=='original' else selected()
    result[attachment] = broken
    with pytest.raises((ValueError, zipfile.BadZipFile)):
        if entry=='original':
            service.export_original_zip(result,saved,None)
        else:
            service.export_bundle(result,saved)
    assert saved.read_bytes() == b'previous download'
    assert set(tmp_path.iterdir()) == {broken,saved,base}


def test_reexport_keeps_existing_and_new_inspection_distinguishable(tmp_path):
    base = tmp_path/'original.zip'
    base.write_bytes(archive_bytes('desktop_file_inspection.json',b'{"source":"old"}'))
    result=dict(original_archive=base, manifest={}, file_inspection={'source':'new'})
    saved=tmp_path/'export.zip'
    service.export_original_zip(result,saved,None)
    with zipfile.ZipFile(saved) as z:
        assert len(z.namelist())==len(set(z.namelist()))
        assert json.loads(z.read('desktop_file_inspection.json'))=={'source':'old'}
        assert json.loads(z.read('desktop_file_inspection.2.json'))=={'source':'new'}


def test_saved_download_releases_cached_input(window,tmp_path):
    saved=tmp_path/'saved.zip'
    saved.write_bytes(archive_bytes('product.dat',b'valid'))
    scan={'rows':[{'original_probe_payload':b'field bytes'}]}
    window.scan=scan
    window.scanner.cached=(tmp_path,(),True,scan)
    window.finish_download(saved)
    assert window.scan is None and window.scanner.cached is None
    assert saved.is_file()


def test_save_dialog_cannot_place_export_in_disposable_workspace(window,monkeypatch):
    from ecodata.desktop import __main__ as ui
    source=Path(window.task.name)/'original.zip'
    source.write_bytes(archive_bytes('field.dat',b'valid'))
    window.result={'original_archive':source}
    window.scan={'signature':()}
    target=source.with_name('user-copy.zip')
    monkeypatch.setattr(ui,'assert_current',lambda scan:None)
    monkeypatch.setattr(ui.QFileDialog,'getSaveFileName',lambda *args:(str(target),'ZIP'))
    monkeypatch.setattr(window,'work',lambda operation,done:pytest.fail('Temporary destination reached export'))
    with pytest.raises(ValueError,match='临时'):
        window.export_now()
    assert source.is_file() and not target.exists()
