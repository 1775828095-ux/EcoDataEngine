import io
import json
import os
from zipfile import ZipFile

import pytest

from ecodata.desktop import csv_index
from ecodata.desktop.file_tools import selected
from ecodata.desktop.scan import Scanner, assert_current


def replace_preserving_time(path, payload):
    old=path.stat()
    assert len(payload)==old.st_size
    path.write_bytes(payload)
    os.utime(path,ns=(old.st_atime_ns,old.st_mtime_ns))
    assert path.stat().st_mtime_ns==old.st_mtime_ns


def test_stale_scan_and_table_index(tmp_path):
    path=tmp_path/'data.csv'
    path.write_bytes(b'station,time,value\na,2020-01,1\n')
    csv_index.build(path)
    row=dict(ref=(path,None))
    headers=['station','time','value']
    assert csv_index.load(row,'utf-8-sig',headers) is not None
    scanner=Scanner()
    scan,_=scanner.scan(path,shallow=True)
    assert scanner.scan(path,shallow=True)[1]['cached']
    replace_preserving_time(path,path.read_bytes().replace(b'2020-01',b'2020-02'))
    with pytest.raises(ValueError):
        assert_current(scan)
    assert not scanner.scan(path,shallow=True)[1]['cached']
    assert csv_index.load(row,'utf-8-sig',headers) is None


def test_nested_caches_separate_archives_and_file_revisions(tmp_path):
    root=tmp_path/'input'
    root.mkdir()
    def zipped(name,data):
        stream=io.BytesIO()
        with ZipFile(stream,'w') as z:z.writestr(name,data)
        return stream.getvalue()
    def outer(data):
        return zipped('inner.zip',zipped('data.txt',data))
    a=root/'a.zip'; b=root/'b.zip'
    a.write_bytes(outer(b'aa'));b.write_bytes(outer(b'bb'))
    def read(name):
        with selected(root,name+'!/inner.zip!/data.txt',tmp_path/'cache') as (path,_,__):
            return path.read_bytes()
    assert read('a.zip')==b'aa' and read('b.zip')==b'bb'
    replace_preserving_time(a,outer(b'cc'))
    assert read('a.zip')==b'cc'


@pytest.mark.parametrize('mode',['duplicate','different_folder','different_model','conflict'])
def test_model_task_duplicate_depends_on_bound_resource(tmp_path,mode):
    from pathlib import Path
    from ecodata.desktop import service
    base=Path(__file__).parents[1]/'examples/ai_round1/calpuff/precipitation'
    raw=(base/'A_NOAA_USCRN_20210701.csv').read_bytes()
    cfg=json.loads((base/'config_NOAA.json').read_bytes())
    doc=dict(schema='ecodata.model-task.v1',model_id='calpuff',input='obs.csv',
             operation='precipitation',configuration=cfg)
    path=tmp_path/'test.zip'
    with ZipFile(path,'w') as z:
        z.writestr('obs.csv',raw)
        z.writestr('a.json',json.dumps(doc))
        other=dict(doc)
        if mode=='different_model':other.update(model_id='swat_plus',input='not-provided.nc')
        if mode=='conflict':other['configuration']=dict(cfg,new_field=True)
        if mode=='different_folder':z.writestr('b/obs.csv',raw.replace(b',0.0',b',2.0',1))
        z.writestr('b/b.json' if mode=='different_folder' else 'copy.json',json.dumps(other))
    scan,_=Scanner().scan(path,shallow=True)
    from ecodata.desktop.native_dispatch import inspect
    reviewed=inspect(Scanner().scan(path)[0],'calpuff')
    assert (reviewed['status']=='declared')==(mode in {'duplicate','different_model'})
    if mode=='duplicate':
        declaration,=reviewed['declarations']
        assert len(declaration['equivalent_files'])==1
    def run():return service.run_original_workbench(scan,'calpuff',tmp_path/'result',declared_only=True)
    if mode in {'different_folder','conflict'}:
        with pytest.raises(ValueError,match='不同原生任务'):run()
    else:
        result=run()
        with ZipFile(result['original_archive']) as z:
            assert z.read('components/PRECIP.DAT')
        validation=result['manifest']['preparation']['tasks'][0]['validation']
        assert validation['skipped_declarations'][0]['reason']==(
            'other_model' if mode=='different_model' else 'equivalent_bound_request')
