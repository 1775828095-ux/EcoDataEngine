"""UI admission is not scientific acceptance; public backend remains required."""
import pytest
from test_desktop_simple_flow import window
from test_desktop_continuation_gate import setup_recipe
import ecodata.desktop.__main__ as desktop


def test_bound_project_can_reach_public_execution_despite_unrelated_bad_proposal(window,monkeypatch):
    monkeypatch.setattr(desktop,'assert_current',lambda scan:None)
    row=setup_recipe(window)
    window.decision_model='camx'
    window.scan={'native_model_probes':{'camx':{'status':'project'}}}
    window.candidates={'C1':object(),'C2':object()}
    window.update_task_checks([dict(candidate='C2',action='fusion',status='条件不足',block_code='unit_unknown',reason='unrelated unresolved pair')])
    calls=[]
    monkeypatch.setattr(window,'execute_now',lambda:calls.append(window.selected_recommendations))
    window.continue_recommendations()
    assert calls==[[row]]
    assert window.original_background_ready()
    assert window.result is None  # Admission never invents a processed product.


def test_skipped_advice_is_visible_but_not_counted_as_missing_data(window):
    from ecodata.desktop.issues import checks
    window.present_issues(checks([dict(candidate='C1',status='条件不足',block_code='coordinate_field',
        disposition='SKIPPED_NOT_PROCESSING_VARIABLE',reason='coordinate is not an observation')]))
    assert '0 项待核实' in window.problem_title.text()
    assert '1 项' in window.problem_title.text()
    assert window.current_issues[0]['status']=='已自动跳过'


def test_empty_selection_continues_bound_project_and_reports_blocked_recipe(window,monkeypatch):
    from ecodata.desktop import service
    from ecodata.core.continuation import receipt
    from PySide6.QtWidgets import QCheckBox

    window.decision_model='camx'
    window.scan={'native_model_probes':{'camx':{'status':'project'}}}
    window.recommendation_rows=[dict(task='C2:fusion',steps=['spatial.blend'],
        execution_release=dict(status='failed',blockers=[dict(reason='recipe_numeric_rejected')]))]
    window.recommendation_checks=[QCheckBox()]
    monkeypatch.setattr(desktop,'assert_current',lambda scan:None)
    monkeypatch.setattr('ecodata.desktop.release_gate.runtime',lambda *a:[])
    captured=[]
    def run(*args,recommendations,**kwargs):
        assert recommendations==()
        return dict(continuation=receipt([],['工程核验']))
    monkeypatch.setattr(service,'run_original_workbench',run)
    monkeypatch.setattr(window,'work',lambda job,done,*,experiment_model=None:done(job(lambda _:None)))
    monkeypatch.setattr(window,'show_result',lambda output,_:captured.append(output))
    window.continue_recommendations()
    assert window.tabs.currentIndex()==2
    report=captured[0]['continuation']
    assert report['status']=='PARTIAL' and report['blocked_steps']==['C2:fusion']
    assert report['completed_steps']==['工程核验']


def test_empty_selection_can_run_independent_research_despite_failed_advice(window,monkeypatch):
    from ecodata.core.continuation import receipt
    from ecodata.desktop import selected_processing
    from PySide6.QtWidgets import QCheckBox

    window.decision_model='data_only'
    window.scan={'research_tasks':{'data_only':[dict(tool='raster_reconstruction')]}}
    window.recommendation_rows=[dict(task='C2:fusion',steps=['spatial.blend'],
        execution_release=dict(status='failed',blockers=[dict(reason='recipe_numeric_rejected')]))]
    window.recommendation_checks=[QCheckBox()]
    monkeypatch.setattr(desktop,'assert_current',lambda scan:None)
    captured=[]
    def independent(scan,tasks,*args,**kwargs):
        assert not tasks
        return dict(continuation=receipt([],['独立任务']))
    monkeypatch.setattr(selected_processing,'run',independent)
    monkeypatch.setattr(window,'work',lambda job,done,*,experiment_model=None:done(job(lambda _:None)))
    monkeypatch.setattr(window,'show_result',lambda output,_:captured.append(output))
    window.continue_recommendations()
    assert captured[0]['continuation']['completed_steps']==['独立任务']
    assert captured[0]['continuation']['blocked_steps']==['C2:fusion']


def test_blocked_task_is_preserved_in_both_downloads(tmp_path):
    import json, zipfile
    from ecodata.desktop import service
    from ecodata.desktop.release_gate import scoped_blocks, record_scoped_blocks

    blocked=scoped_blocks([dict(task='C2:fusion',steps=['spatial.blend'],execution_release={
        'status':'failed','blockers':[dict(reason='recipe_numeric_rejected')]})])
    base=tmp_path/'component.zip'
    with zipfile.ZipFile(base,'w') as archive:archive.writestr('unchanged.dat',b'1')
    original=dict(original_archive=base,manifest=dict(final_check=dict(format={'status':'PASS'},
        project={'status':'NOT_REQUESTED'},native={'status':'NOT_REQUESTED'})))
    selected=dict(files=[('product.dat',b'2')],local={'artifacts':[]},original_report=[],search=None,
                  source_formats=[],target_format='test',processing_completed=True)
    for name,result in [('original',original),('selected',selected)]:
        record_scoped_blocks(result,blocked)
        assert result['continuation']['status']=='PARTIAL'
        path=tmp_path/(name+'.zip')
        if name=='original':
            service.export_original_zip(result,path,None)
        else:
            service.export_bundle(result,path)
        with zipfile.ZipFile(path) as archive:
            assert archive.testzip() is None
            details=json.loads(archive.read('desktop_issues.json'))
            assert any(row['target']=='C2:fusion' and row['status']=='仅该步骤受阻' for row in details)
            assert archive.read('unchanged.dat' if name=='original' else 'product.dat') in (b'1',b'2')


@pytest.mark.parametrize('duplicate',[False,True])
def test_offline_window_runs_declared_noaa_component_and_exports(window,monkeypatch,tmp_path,duplicate):
    import json, zipfile
    from pathlib import Path
    from ecodata.desktop import service

    source=Path(__file__).parents[1]/'examples/ai_round1/calpuff/precipitation'
    name='A_NOAA_USCRN_20210701.csv'
    original=(source/name).read_bytes()
    config=json.loads((source/'config_NOAA.json').read_text())
    package=tmp_path/'declared.zip'
    with zipfile.ZipFile(package,'w') as archive:
        document=json.dumps(dict(schema='ecodata.model-task.v1',model_id='calpuff',
            operation='precipitation',input=name,configuration=config))
        archive.writestr('request.json',document)
        if duplicate:archive.writestr('copy.json',document)
        archive.writestr(name,original)
    monkeypatch.setattr(window,'effective_api_key',lambda:'')
    monkeypatch.setattr(service,'send',lambda *a,**k:(_ for _ in ()).throw(AssertionError('offline')))
    def sync(fn,finish,*,feedback=None,experiment_model=None):
        finish(fn(lambda _:None,feedback) if feedback else fn(lambda _:None))
    monkeypatch.setattr(window,'work',sync)
    window.set_decision_model('calpuff');window.path.setText(str(package))
    window.start_workflow();window.batch_timer.stop();window.prepare_edited_batches()
    assert window.tabs.currentIndex()==1 and window.original_background_ready()
    assert window.scan['file_agent_audit']['status']=='LOCAL_FALLBACK'
    window.continue_recommendations()
    assert window.tabs.currentIndex()==2 and window.export_button.isEnabled()
    assert window.result['manifest']['final_check']['format']['status']=='PASS'
    downloaded=tmp_path/'offline-result.zip'
    monkeypatch.setattr(desktop.QFileDialog,'getSaveFileName',lambda *a:(str(downloaded),''))
    window.export_now()
    with zipfile.ZipFile(downloaded) as archive:
        assert archive.testzip() is None
        assert any(n.upper().endswith('PRECIP.DAT') for n in archive.namelist())
        inspection=json.loads(archive.read('desktop_file_inspection.json'))
        assert inspection['status']=='LOCAL_FALLBACK' and inspection['api_receipts']==[]
        assert any(r['stage']=='线上识别' for r in json.loads(archive.read('desktop_issues.json')))
    with zipfile.ZipFile(package) as archive:assert archive.read(name)==original


def test_online_failure_reuses_local_evidence_without_admitting_unknown_fusion(tmp_path,monkeypatch):
    from ecodata.desktop import file_agent

    src=tmp_path/'measurements.csv'
    src.write_text('date,value\n2020-01-01,1\n')
    indexed,_=file_agent.scan_index(src,model='data_only')
    def interrupted(scan,summary,cache,mock,key,progress,feedback,tools):
        assert tools.call('read_header',dict(path=''))['ok']
        tools.api_receipts.append({'usage':{'total_tokens':12}})
        raise OSError('simulated connection loss after one response')
    monkeypatch.setattr(file_agent,'_run',interrupted)
    reply,checked,gated,_,_,full=file_agent.run(indexed,{'target_model':{'id':'data_only'}},{},
        False,'test-only',lambda _:None,lambda _:None)
    audit=full['file_agent_audit']
    assert audit['status']=='LOCAL_FALLBACK' and audit['timing']['session_cache_removed']
    assert audit['timing']['cache_hits']==1 and len(reply['api_receipts'])==1
    assert not checked and not gated and not full['research_tasks']['data_only']


def test_plain_netcdf_offline_header_has_no_archive_staging_limit(tmp_path):
    from netCDF4 import Dataset
    from ecodata.desktop import file_agent

    src=tmp_path/'field.nc'
    with Dataset(src,'w',format='NETCDF3_CLASSIC') as ds:
        ds.createDimension('station',1)
        var=ds.createVariable('temperature','f4',('station',))
        var.units='K';var[:]=[290]
    try:
        with src.open('ab') as f:f.truncate(64*1024**2+1)
        indexed,_=file_agent.scan_index(src,model='data_only')
        *_,full=file_agent.run(indexed,{'target_model':{'id':'data_only'}},{},False,None,None,None)
        assert full['file_agent_audit']['local_budget']['members_deferred_for_staging']==0
        assert any(f['name']=='temperature' for r in full['rows'] for f in r['fields'])
    finally:
        src.unlink(missing_ok=True)


@pytest.fixture
def scanned_rain_component(window, monkeypatch, tmp_path):
    import hashlib, json, zipfile
    from pathlib import Path
    from netCDF4 import Dataset

    source=Path(__file__).parents[1]/'examples/ai_round1/calpuff/precipitation'
    name='A_NOAA_USCRN_20210701.csv'
    bad=tmp_path/'bad.nc'
    with Dataset(bad,'w') as ds:
        ds.createDimension('time',3)
        clock=ds.createVariable('time','f8',('time',))
        clock.units='hours since 2000-01-01';clock.axis='T';clock[:]=[0,1,1]
        field=ds.createVariable('temperature','f4',('time',))
        field.units='K';field.standard_name='air_temperature';field[:]=[280,281,282]
    package=tmp_path/'example.zip'
    with zipfile.ZipFile(package,'w') as archive:
        archive.write(source/name,name)
        archive.write(bad,bad.name)
        archive.writestr('request.json',json.dumps(dict(schema='ecodata.model-task.v1',model_id='calpuff',
            operation='precipitation',input=name,configuration=json.loads((source/'config_NOAA.json').read_text()))))
    fingerprint=hashlib.sha256(package.read_bytes()).hexdigest()
    monkeypatch.setattr(window,'effective_api_key',lambda:'')
    def sync(fn,finish,*,feedback=None,experiment_model=None):
        finish(fn(lambda _:None,feedback) if feedback else fn(lambda _:None))
    monkeypatch.setattr(window,'work',sync)
    window.set_decision_model('calpuff');window.path.setText(str(package))
    window.start_workflow();window.batch_timer.stop();window.prepare_edited_batches()
    def recipe(task,file,field):
        i=next(i for i,row in enumerate(window.scan['rows']) if row['name'].endswith('!/'+file))
        return dict(task=task,id=field,steps=['engineering.port_binding'],execution_fields=[(i,field)],
                    execution_release={'status':'released'})
    rain=recipe('C1:precipitation',name,'rain_previous_hour_mm')
    invalid=recipe('C2:temperature',bad.name,'temperature')
    return package, fingerprint, rain, invalid


def test_late_rejection_keeps_independent_declared_rain_product(window, monkeypatch, tmp_path, scanned_rain_component):
    import hashlib, json, zipfile
    from PySide6.QtWidgets import QCheckBox
    from ecodata.desktop import service

    package,fingerprint,rain,invalid=scanned_rain_component
    calls=[]
    worker=service.run_original_workbench
    def observe(*args,**kwargs):
        calls.append(kwargs)
        return worker(*args,**kwargs)
    monkeypatch.setattr(service,'run_original_workbench',observe)
    window.recommendation_rows=[rain,invalid];window.recommendation_checks=[QCheckBox(),QCheckBox()]
    for check in window.recommendation_checks:check.setChecked(True)
    window.continue_recommendations()
    assert window.tabs.currentIndex()==2 and window.export_button.isEnabled()
    assert len(calls)==1 and calls[0]['recommendations']==(rain,)
    assert [item['task_ids'] for item in calls[0]['runtime_exclusions']]==[['C2:temperature']]
    decision=next(r for r in window.result['continuation']['decisions'] if r['target']=='C2:temperature')
    assert decision['action']=='BLOCK_STEP' and 'bad.nc' in decision['reason'] and '时间戳' in decision['reason']
    assert window.result['continuation']['status']=='PARTIAL'
    downloaded=tmp_path/'result.zip'
    monkeypatch.setattr(desktop.QFileDialog,'getSaveFileName',lambda *a:(str(downloaded),''))
    window.export_now()
    with zipfile.ZipFile(downloaded) as archive:
        assert archive.testzip() is None
        assert hashlib.sha256(archive.read('components/PRECIP.DAT')).hexdigest()==(
            'be66bf8769750f815d506c2a2454ca8bb658e2a682aaa720ad6613fb2543c299')
        assert any(item['target']=='C2:temperature' and 'bad.nc' in item['problem']
                   for item in json.loads(archive.read('desktop_issues.json')))
    assert hashlib.sha256(package.read_bytes()).hexdigest()==fingerprint


@pytest.mark.parametrize('entry',['default','selected'])
def test_rejected_declared_input_cannot_restart(window,monkeypatch,tmp_path,scanned_rain_component,entry):
    import json,zipfile
    from PySide6.QtWidgets import QCheckBox
    from ecodata.desktop import service
    from ecodata.desktop.selected_processing import run

    _,_,rain,_=scanned_rain_component
    # Old authorization names a field that is absent from the declared component's own source.
    rain.update(execution_fields=[(rain['execution_fields'][0][0],'unknown_column')],autonomous_recommendation=True)
    if entry=='default':
        monkeypatch.setattr(service,'prepared_graph_provider',lambda *a,**k:pytest.fail('rejected provider restarted'))
        window.recommendation_rows=[rain];window.recommendation_checks=[QCheckBox()]
        window.recommendation_checks[0].setChecked(True)
        window.continue_recommendations()
        result=window.result
    else:
        task=dict(recipes=[['engineering.port_binding']],route='structure_conversion',runtime_fields=rain['execution_fields'])
        result=run(window.scan,[(rain['task'],task)],tmp_path/'selected',model_id='calpuff')
    assert not result['processing_completed'] and not result.get('original_archive')
    assert result['continuation']['status']=='BLOCKED' and not result['continuation']['completed_steps']
    assert rain['task'] in result['continuation']['blocked_steps']
    assert any('重叠' in item['reason'] for item in result['failed_tasks'])
    destination=tmp_path/f'{entry}-blocked.zip'
    if entry=='default':
        monkeypatch.setattr(desktop.QFileDialog,'getSaveFileName',lambda *a:(str(destination),''))
        window.export_now()
    else:
        service.export_bundle(result,destination)
    with zipfile.ZipFile(destination) as archive:
        assert archive.testzip() is None and not any(n.endswith('PRECIP.DAT') for n in archive.namelist())
        assert any(row['target']==rain['task'] and '执行字段已变化' in row['problem']
                   for row in json.loads(archive.read('desktop_issues.json')))


def test_runtime_rechecks_alternatives_and_invalidates_changed_input(tmp_path,monkeypatch):
    import pytest
    from ecodata.desktop import release_gate as gate
    from ecodata.desktop.scan import inventory

    source=tmp_path/'source.csv';source.write_text('values\n1\n')
    scan=dict(path=source,signature=tuple(inventory(source)),rows=[dict(name='a.csv'),dict(name='b.csv')])
    def proposal(task,id,i):
        return dict(task=task,id=id,steps=['engineering.port_binding'],execution_fields=[(i,'v')])
    bad=proposal('A','bad',0);alternative=proposal('A','alternative',1);other=proposal('B','other',1)
    seen=[]
    def verify(scan,task,folder):
        index,_,_=task['fields'][0]
        seen.append(index)
        if index==0:raise ValueError('invalid input')
        return [dict(source='b.csv')]
    monkeypatch.setattr(gate,'_runtime_fields',verify)
    passed,_,failures,decisions=gate.runtime_selection(scan,[bad,alternative,other],tmp_path)
    assert passed==(alternative,other) and seen==[0,1]
    assert len(failures)==1 and failures[0]['task_ids']==['A'] and failures[0]['id']=='bad'
    assert len(decisions)==1 and decisions[0]['action']=='CONTINUE_WITH_WARNING'
    def replace_input(*args):
        source.write_text('values\n2\n3\n')
        raise ValueError('field error')
    monkeypatch.setattr(gate,'_runtime_fields',replace_input)
    with pytest.raises(ValueError,match='原文件已变化'):
        gate.runtime_selection(scan,[bad],tmp_path)
