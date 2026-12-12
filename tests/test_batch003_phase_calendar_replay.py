"""Batch 3 #54: narrow exact-calendar EQM and real phased DQM regression."""
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.prior_graph_replay import SELECTION_POLICY
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop import field_workflows
from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from ecodata.desktop.workflow_alternatives import include_training_resources
from test_workflow_dqm_replay_isolated import cases, VAR

def exact_ctx(tmp_path, algorithm, *, broken=None):
    app,hist,ref=cases()
    original_app=app.copy(deep=True)
    full=pd.DatetimeIndex(app.time.values)
    declared=full[::2]
    if broken=='missing_application_day':
        app=app.drop_sel(time=declared[11])
    if broken=='overlap':
        hist=hist.assign_coords(time=hist.time+np.timedelta64(730,'D'))
        ref=ref.assign_coords(time=ref.time+np.timedelta64(730,'D'))
        for obj in (hist,ref):
            obj['time_bounds']+=np.timedelta64(730,'D')
    if broken=='missing_training_day':
        bad=pd.Timestamp(hist.time.values[120])
        hist=hist.drop_sel(time=bad)
        ref=ref.drop_sel(time=bad)
    hist=hist.assign_attrs(ecodata_training_window_policy=SELECTION_POLICY)
    if broken!='wrong_policy':
        ref=ref.assign_attrs(ecodata_training_window_policy=SELECTION_POLICY)
    # Separate held-out file, an independent synthetic physical generating law.
    # It is not an output of the training kernels and never enters their ports.
    reference=original_app.sel(time=declared).copy(deep=True)
    idx=np.arange(len(declared))[:,None,None]
    reference[VAR].values[:]=16.6+5.4*np.sin(2*np.pi*idx/183)+.7*np.cos(.7*idx)
    reference=reference.assign_attrs(source_id='independent-heldout-synthetic-grid',source_role='independent_validation',split='holdout')
    paths=dict(app=app,hist=hist,ref=ref,hold=reference)
    for name,ds in paths.items():
        ds.to_netcdf(tmp_path/(name+'.nc'))
    scan,_=Scanner().scan(tmp_path)
    scan['workflow_min_acceptance_days']=60
    ids,checked={},{}
    for i,row in enumerate(scan['rows'],1):
        j,field=next((j,field) for j,field in enumerate(row['fields'],1) if field['name']==VAR)
        ident=f'D{i}.F{j}'
        ids[row['name']]=ident
        checked[ident]=dict(variable_name=VAR,header=field.get('original_header',VAR))
    p=make_field_workflow_protocol(scan,{'fields':[ids['app.nc'],ids['hold.nc']]},{'target_unit':'mm/day'},checked)
    include_training_resources(scan,p,checked)
    proposed=dict(nodes=[dict(id='a',algorithm='bridge.select_time',parents=[ids['app.nc']],parameters=dict(
            timestamps=[str(x) for x in declared])),
        dict(id='b',algorithm=algorithm,parents=['a'],parameters=dict(nquantiles=10))],output='b')
    row=field_workflow_option(dict(graph=proposed),dict(id='batch003-54',field_workflow_protocol=p))
    assert row['automatic_connections'][-1]['fields']=={'historical_simulation':ids['hist.nc'],'training_reference':ids['ref.nc']}
    assert row['acceptance_reference']==ids['hold.nc']
    assert row['graph']['nodes'][1]['parameters']['replay_training_prefix'] is True
    return scan,row,declared,paths

@pytest.mark.parametrize('algorithm',['bias.xsdba_eqm','bias.xsdba_dqm'])
def test_scanner_real_development_and_locked_acceptance_refit_actual_prior_phase(tmp_path,algorithm):
    scan,row,declared,files=exact_ctx(tmp_path,algorithm)
    field_workflows.verify(scan,[row])
    assert row['field_trial_passed'],row['field_trials']
    lock=scan['_workflow_sample_locks'][(row['task'],VAR)]
    assert len(lock.days)==73 and set(lock.days).isdisjoint(*scan['_workflow_development_days'].values())
    assert row['_workflow_frozen']['graph']['nodes'][0]['parameters']['timestamps']==[str(x) for x in declared]
    from ecodata.desktop.workflow_sampling import prepare
    plan=prepare(scan,row,platform_registry(),locked=lock)
    _,_,locked_receipt=field_workflows.execute(scan,row,plan=plan,window=lock.window,
                                               frozen_graph=row['_workflow_frozen']['graph'])
    fitted=locked_receipt['resources']['prior_graph_replay']
    assert fitted['training_records']==len(lock.days)
    assert fitted['time_selection']['phase_only_history']
    assert fitted['training_start'].startswith('2021-') and fitted['training_end'].startswith('2021-')
    assert not fitted['time_selection']['application_timestamps_reused']
    result=field_workflows.selected_result(scan,row)
    assert scan['_workflow_sample_locks'][(row['task'],VAR)]==lock
    evidence=result['original_report'][0]
    assert evidence['formal_acceptance']['score']['status']=='scored'
    assert evidence['formal_acceptance']['score']['pairs']==4*len(lock.days)
    assert np.isfinite(evidence['formal_acceptance']['score']['rmse'])
    assert not evidence['resources']['prior_graph_replay']['used_application_values_for_fitting']
    ok=[t for t in row['field_trials'] if t['status']=='PASS'][-1]
    developed=ok['resources']['prior_graph_replay']
    assert developed['time_selection']['phase_only_history']
    assert developed['time_selection']['applications_verified_by_header_only']
    assert developed['training_records']>=20
    assert developed['training_start'].startswith('2021-')
    assert not developed['time_selection']['application_timestamps_reused']
    # Compare full product to direct B on truly preselected, separately sourced
    # earlier history. Neither current application nor formal reference can
    # match the manual input if inadvertently used for B's training.
    hor=files['hist'].isel(time=slice(None,None,2))
    obs=files['ref'].isel(time=slice(None,None,2))
    data=files['app'].sel(time=declared)
    ctx=AlgorithmContext((EcoDataBundle(data),),VAR,'continuous',parameters=dict(
        training_reference=obs[VAR].assign_attrs(split='train'), historical_simulation=hor[VAR].assign_attrs(split='train')),
        model_constraints={'unit':'mm/day'})
    single=dict(nodes=[dict(id='b',algorithm=algorithm,parents=['source:0'],parameters=dict(nquantiles=10))],output='b')
    direct=UnifiedAlgorithmPipeline(platform_registry()).run_graph(ctx,single,auto_bridge=False).data.dataset
    with xr.open_dataset(BytesIO(result['files'][0][1])) as reopened:
        np.testing.assert_array_equal(reopened.time.values,declared.values)
        np.testing.assert_allclose(reopened[VAR].values,direct[VAR].values,atol=1e-9)
        assert reopened.attrs['bias_adjustment_applied']==algorithm

@pytest.mark.parametrize('bad,why',[('missing_application_day','complete checked year'),
    ('wrong_policy','same declared UTC calendar subset policy'),
    ('missing_training_day','complete regular prior/application calendar year'),
    ('overlap','must end before')])
def test_clock_and_provenance_rejected_before_fitting(tmp_path,bad,why):
    scan,row,_,_=exact_ctx(tmp_path,'bias.xsdba_eqm',broken=bad)
    field_workflows.verify(scan,[row])
    assert not row['field_trial_passed']
    assert why in row['description'],row['field_trials']
