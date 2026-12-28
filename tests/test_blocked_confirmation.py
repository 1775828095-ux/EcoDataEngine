"""Controlled functional tests, not environmental accuracy evidence."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from ecodata.algorithms.platform_search import BlockedReference,BlockedSearchValidation,SearchValidation
from ecodata.evaluation.blocked_confirmation import time_blocks,review


def data(n=12):
    a=xr.DataArray(np.ones((n,1,1))*10,dims=('time','lat','lon'),
        coords=dict(time=pd.date_range('2000-01-01',periods=n,freq='h'),lat=[1.],lon=[2.]),
        attrs=dict(units='K',split='search_validation'),name='t')
    return a,a.to_dataset().copy(deep=True)


def held_scores(ref,*datasets):
    clock=ref.time+np.timedelta64(1,'D')
    evaluator=BlockedReference(ref.assign_coords(time=clock),'t')
    return [evaluator(ds.assign_coords(time=clock)) for ds in datasets]


def test_explicit_temporal_conflict_rejected_before_search(tmp_path):
    from ecodata.algorithms import platform_search as api
    ref,_=data()
    selection=api.SearchValidation(ref,'t')
    confirmation=api.DatasetReference(ref.isel(time=slice(-3,None)),'t')
    with pytest.raises(ValueError,match='strictly after'):
        api.submit_search([],dict(task='temporal',variable='t'),confirmation,tmp_path,validation=selection)
    assert not (tmp_path/'attempts.jsonl').exists()


def test_block_objective_actually_differs_from_pooled_error():
    ref,ds=data(8);evaluator=BlockedSearchValidation(ref,'t')
    ds.t.values[-3:]+=3
    metrics=evaluator(ds)
    assert metrics['objective']==pytest.approx(1)
    assert metrics['RMSE']==pytest.approx(np.sqrt(27/8))
    assert metrics['block_support']['sufficient']
    assert SearchValidation(ref,'t')(ds)['objective']==metrics['RMSE']


def test_duplicate_or_bad_time_rejected_and_us_ns_same_windows():
    ref,_=data()
    us=ref.assign_coords(time=ref.time.values.astype('datetime64[us]'))
    assert time_blocks(ref)==time_blocks(us)
    with pytest.raises(ValueError,match='unique'):time_blocks(ref.isel(time=[0,0,1]))
    with pytest.raises(ValueError,match='increasing'):time_blocks(ref.isel(time=slice(None,None,-1)))
    with pytest.raises(ValueError,match='Explicit datetime'):time_blocks(ref.assign_coords(time=np.arange(len(ref.time))))


@pytest.mark.parametrize('geometry',['regular','curvilinear','paired'])
@pytest.mark.parametrize('with_time',[False,True])
def test_named_coordinate_blocks_and_ranking_survive_dimension_permutation(geometry,with_time):
    from ecodata.algorithms.spatial_selection_protocol import spatial_blocks
    t,y,x=np.indices((12,4,6))
    ref=xr.DataArray(t+0.1*y+0.02*x,dims=('time','lat','lon'),
        coords=dict(time=pd.date_range('2020-01-01',periods=12),lat=np.arange(4.),lon=np.arange(6.)),
        name='t',attrs=dict(units='K',split='search_validation'))
    bad_region=ref.copy(data=(y==0)&(x<3))
    if geometry=='curvilinear':
        def transform(a):
            return a.rename(lat='j',lon='i').assign_coords(
                lat=(('j','i'),y[0]+0.01*x[0]),lon=(('j','i'),x[0]+0.02*y[0]))
        ref,bad_region=transform(ref),transform(bad_region)
    if geometry=='paired':
        ref=ref.stack(station=('lat','lon')).reset_index('station')
        bad_region=bad_region.stack(station=('lat','lon')).reset_index('station')
    if not with_time:
        ref,bad_region=(a.isel(time=0,drop=True) for a in (ref,bad_region))
    axes=['space','time'] if with_time else ['space']
    local=ref.copy(data=(ref+xr.where(bad_region,4.,0.2)).values)
    uniform=ref.copy(data=ref.values+0.9)
    normal=BlockedSearchValidation(ref,'t',axes=axes)
    other=BlockedSearchValidation(ref.transpose(),'t',axes=axes)
    assert normal.protocol==other.protocol
    original=normal(local.to_dataset())
    transposed=other(local.to_dataset())
    check=BlockedReference(ref.transpose(),'t',axes=axes)(local.transpose().to_dataset())
    assert transposed['evaluation_fingerprint']==original['evaluation_fingerprint']
    assert check['block_support']==original['block_support']
    assert [r['metrics']['RMSE'] for r in check['block_metrics']]==pytest.approx(
        [r['metrics']['RMSE'] for r in original['block_metrics']])
    # Independent oracle: group physical coordinates, never the candidate's memory offsets.
    lat=ref.lat.values if geometry=='paired' or geometry=='curvilinear' else y[0]
    lon=ref.lon.values if geometry=='paired' or geometry=='curvilinear' else x[0]
    groups=spatial_blocks(pd.DataFrame(dict(longitude=lon.ravel(),latitude=lat.ravel())))
    errors=np.where(((y[0]==0)&(x[0]<3)).ravel(),4.,0.2)
    expected=np.mean([np.sqrt(np.mean(errors[groups==g]**2)) for g in np.unique(groups)])
    assert original['objective']==pytest.approx(expected)
    assert transposed['objective']==pytest.approx(expected)
    assert (expected<0.9)==(transposed['objective']<other(uniform.to_dataset())['objective'])


def test_sparse_reference_counts_dates_in_the_actual_time_and_space_block():
    ref,_=data(12)
    ref=ref.squeeze(('lat','lon'),drop=True).expand_dims(lat=np.arange(4),lon=np.arange(6))
    time=ref.time
    ref=ref.where((time.dt.hour%2==0) & ((ref.lat>1)|(ref.lon>2)|(time.dt.hour==0)))
    plans=[BlockedSearchValidation(a,'t',axes=['space','time']).blocks for a in (ref,ref.transpose())]
    assert plans[0]==plans[1]
    block=next(b for b in plans[0]['blocks'] if b['id']=='0|time-block-0')
    assert block['indices']==[0] and len(block['times'])==1 and block['status']=='INSUFFICIENT'
    assert sum(len(b['indices']) for b in time_blocks(ref)['blocks'])==6


def test_recovery_mask_positions_follow_named_reference_dimensions():
    ref,_=data(6)
    ref=ref.squeeze(('lat','lon'),drop=True).expand_dims(station=['a','b']).transpose('time','station')
    ds=ref.to_dataset()
    mask=np.zeros((2,6),dtype='uint8')
    mask[0,3]=1
    ds['filled']=(('station','time'),mask)
    ds.t.attrs['recovery_mask']='filled'
    evaluator=BlockedSearchValidation(ds,'t',axes=['time'])
    prediction=ds[['t']].copy(deep=True)
    prediction.t.loc[dict(time=ref.time[3],station='a')]=np.nan
    assert evaluator(prediction)['denominator']==11


def test_spatial_queue_rejects_mismatched_geometry_and_collocated_station_leakage():
    from ecodata.evaluation.blocked_confirmation import validate_partition_support
    ref=xr.DataArray([1.,2.,3.],dims='station',coords=dict(lat=('station',[2,2,3]),lon=('station',[4,4,5])),
                     attrs=dict(split='search_validation'),name='t')
    evaluator=BlockedSearchValidation(ref,'t',axes=['space'])
    assert len(evaluator.blocks['locations'])==2
    assert all(b['unique_locations']==1 for b in evaluator.blocks['blocks'])
    other=ref.assign_coords(lat=ref.lat.astype(float),lon=ref.lon.astype(float))
    with pytest.raises(ValueError,match='overlap'):
        validate_partition_support(evaluator.blocks,BlockedReference(other,'t',axes=['space']).blocks)
    with pytest.raises(ValueError,match='coordinate queue'):
        evaluator(ref.assign_coords(lon=ref.lon+1).to_dataset())
    with pytest.raises(ValueError,match='every spatial index'):
        BlockedSearchValidation(ref.expand_dims(level=[1,2]),'t',axes=['space'])


def test_irregular_times_use_elapsed_windows_not_assumed_hourly_rows():
    ref,_=data(9)
    times=pd.Timestamp('2000-01-01')+pd.to_timedelta([0,1,2,20,21,22,40,41,42],unit='h')
    plan=time_blocks(ref.assign_coords(time=times))
    assert [r['indices'] for r in plan['blocks']]==[[0,1,2],[3,4,5],[6,7,8]]


def test_every_prediction_required_and_no_successful_subset():
    ref,ds=data();evaluator=BlockedSearchValidation(ref,'t')
    ds.t.values[4]=np.nan
    with pytest.raises(ValueError,match='Incomplete'):evaluator(ds)


def test_local_degradation_is_disclosed_not_an_automatic_rejection():
    ref,ds=data();baseline=ds.copy(deep=True);baseline.t.values[:]+=2
    candidate=ds.copy(deep=True);candidate.t.values[-4:]+=3
    evaluator=BlockedSearchValidation(ref,'t')
    a,b=evaluator(candidate),evaluator(baseline)
    assert a['RMSE']<b['RMSE']
    c,d=held_scores(ref,candidate,baseline)
    decision=review(a,b,c,d,quality_pass=True)
    assert decision['status']=='TRIAL_AVAILABLE' and not decision['recommended']
    assert decision['selection']['aggregate_gain']
    assert decision['selection']['local_risk']['degraded_blocks']==1
    old=review(a,b,c,d,quality_pass=True,policy_version='blocked_confirmation_v1')
    assert old['status']=='NO_STABLE_SELECTION_GAIN'
    risk = dict(unit=a['evaluation_definition']['unit'], basis='Frozen task tolerance', max_rmse_increase=1.1)
    assert review(a,b,c,d,quality_pass=True,risk_limits=risk,require_stable_gain=False)['recommended']
    risk['max_rmse_increase'] = .1
    assert review(a,b,c,d,quality_pass=True,risk_limits=risk,
                  require_stable_gain=False)['status'] == 'LOCAL_RISK_FAILED'


def test_one_shot_confirmation_failure_and_stable_pass():
    ref,ds=data();baseline=ds.copy(deep=True);baseline.t.values[:]+=2
    evaluator=BlockedSearchValidation(ref,'t')
    a,b=evaluator(ds),evaluator(baseline)
    bad=ds.copy(deep=True);bad.t.values[:]+=3
    c,d=held_scores(ref,bad,baseline)
    failed=review(a,b,c,d,quality_pass=True)
    assert failed['status']=='CONFIRMATION_FAILED' and failed['confirmation_retries']==0
    assert not failed['confirmation_used_for_search']
    c,d=held_scores(ref,ds,baseline)
    good=review(a,b,c,d,quality_pass=True)
    assert good['recommended']
    assert review(a,b,c,d,quality_pass=False)['status']=='QUALITY_FAILED'


def test_two_times_cannot_be_promoted_to_sufficient_evidence():
    ref,ds=data(2);evaluator=BlockedSearchValidation(ref,'t')
    base=ds.copy(deep=True);base.t.values[:]+=2
    a,b=evaluator(ds),evaluator(base)
    c,d=held_scores(ref,ds,base)
    decision=review(a,b,c,d,quality_pass=True)
    assert decision['status']=='TRIAL_AVAILABLE'
    assert decision['evidence_status']=='INSUFFICIENT'
    assert not decision['recommended']


def test_baseline_queue_mismatch_rejected():
    a,ds=data();metrics=BlockedSearchValidation(a,'t')(ds)
    changed,other=data(15);comparison=BlockedSearchValidation(changed,'t')(other)
    with pytest.raises(ValueError,match='queues'):review(metrics,comparison,metrics,metrics,quality_pass=True)


def test_reusing_selection_for_confirmation_is_rejected():
    ref,ds=data();metrics=BlockedSearchValidation(ref,'t')(ds)
    with pytest.raises(ValueError,match='disjoint'):review(metrics,metrics,metrics,metrics,quality_pass=True)


def test_blocked_objective_changes_actual_executor_ranking(tmp_path):
    from ecodata.algorithms.contracts import AlgorithmSpec,AlgorithmResult,Compatibility
    from ecodata.algorithms.registry import AlgorithmRegistry
    from ecodata.algorithms.field_mutation import GraphMutation
    from ecodata.core.schemas import EcoDataBundle
    from test_series_fusion import data as series,context
    class Curve:
        def __init__(self,name,values):
            self.values=values
            self.spec=AlgorithmSpec(name,name,'1','test','available',('time',),('continuous',),
                input_contract=dict(source_arity=1,parameter_domains={},deterministic=True,state_complete=True))
        def compatibility(self,context):return Compatibility(True,())
        def run(self,context):
            assert context.validation_reference is None
            ds=context.sources[0].dataset.copy(deep=True)
            ds.precipitation.values[:,0,0]=self.values
            return AlgorithmResult(EcoDataBundle(ds),self.spec.id,dict(functional_fixture=True))
    source=series([0]*8);reference=series([10]*8).precipitation
    reference.attrs['split']='search_validation'
    registry=AlgorithmRegistry()
    for plugin in [Curve('test.a',[10]*5+[13]*3),Curve('test.b',[11.5]*8)]:registry.register(plugin)
    for name,evaluator,expected in [('blocked',BlockedSearchValidation(reference,'precipitation'),'test.a'),('legacy',None,'test.b')]:
        folder=tmp_path/name;folder.mkdir()
        engine=GraphMutation(context(source),registry,dict(soft_guidance=False,response_scoring=dict(enabled=False)),{},
            reference,folder,dict(objective_limit=10,proposal_limit=30,wall_seconds=10),11,evaluator=evaluator)
        try:
            for operation in ['test.a','test.b']:
                key=engine.intern(operation,['s0'],{});assert engine.execute(key,'functional_check')['status']=='ELIGIBLE_OUTPUT'
            assert engine.records[engine.best()['key']]['operation']==expected
        finally:engine.close()


def test_station_choice_keeps_order_and_requires_block_evidence():
    from ecodata.algorithms.field_mutation import _station_validation_choice
    ref, ds = data()
    evaluate = BlockedSearchValidation(ref, 't')

    def row(key, errors):
        x = ds.copy(deep=True)
        x.t.values[:, 0, 0] += np.repeat(errors, 4)
        return dict(key=key, origin='source_baseline' if key == 's0' else 'mutation',
                    metrics=evaluate(x), quality=dict(status='PASS'))

    first = row('lowest_mean', [0., 0., 4.])
    second = row('stable', [2., 2., 2.])
    third = row('stable2', [2.5, 2.5, 2.5])
    source = row('s0', [3., 3., 3.])
    assert first['metrics']['objective'] < second['metrics']['objective']
    assert _station_validation_choice([first, second, third, source], first) is second
    assert _station_validation_choice([second, third, source], second) is second
    assert _station_validation_choice([first, source], first) is first
    second['quality']['status'] = 'FAIL'
    assert _station_validation_choice([first, second, third, source], first) is third
    source['metrics']['block_support']['sufficient'] = False
    assert _station_validation_choice([first, third, source], first) is first
