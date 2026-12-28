import numpy as np
import pandas as pd
import pytest
import xarray as xr
from ecodata.algorithms.spatial_selection_protocol import split_locations
from ecodata.algorithms.precipitation_response import fit_occurrence, review_response
from ecodata.evaluation.field_distortions import SCENARIOS, distort


def test_directional_split_preserves_complete_disjoint_support():
    x,y=np.meshgrid(range(9),range(8))
    frame=pd.DataFrame(dict(station_id=np.arange(x.size).astype(str),longitude=x.ravel(),latitude=y.ravel()))
    base=split_locations(frame,23)
    for target,expected in [([[-5,4]],'longitude_strips'),([[4,12]],'latitude_strips'),([[4,4]],'grouped_blocks')]:
        plan=split_locations(frame,23,target_xy=target)
        assert plan['geometry']==expected
        assert plan['test_ids']==base['test_ids']
        assert sorted(i for _,v in plan['folds'] for i in v)==sorted(base['selection_ids'])
        blocks=plan['block_by_station']
        for train,held in plan['folds']:
            assert not set(train+held).intersection(plan['test_ids'])
            assert not {blocks[k] for k in train}.intersection(blocks[k] for k in held)


def test_fit_scales_with_input_and_needs_dry_and_wet_evidence():
    frame=pd.DataFrame(dict(background=[0,.01,.02,.1,.8,2],observed=[0,0,0,.2,2,4]))
    first,second=xr.Dataset(),xr.Dataset()
    fit_occurrence(frame,first)
    fit_occurrence(frame*100,second)
    assert .02 < first.dry_cutoff < .1
    assert np.isclose(second.dry_cutoff,100*first.dry_cutoff)
    assert np.isclose(first.wet_scale,second.wet_scale)
    empty=xr.Dataset()
    fit_occurrence(frame.assign(observed=1),empty)
    assert 'dry_cutoff' not in empty


def test_cf_precipitation_amount_requires_the_same_wet_day_check():
    from ecodata.algorithms.precipitation_response import amount
    assert amount('lwe_thickness_of_precipitation_amount', 'accumulation')
    assert not amount('lwe_thickness_of_precipitation_amount', 'instantaneous')
    assert not amount('precipitation_flux', 'accumulation')


def test_confirmation_dry_day_regression_is_visible_even_when_rmse_improves():
    def field(x):
        return xr.Dataset({'rainfall':('time',x)},coords={'time':range(6)})
    background=field([0,20,0,0,20,0])
    candidate=field([0,10,0,.001,10,0])
    ref=field([0,10,0,0,10,0]).rainfall
    report=review_response(candidate,background,[ref[:3],ref[3:]],'rainfall')
    assert report['selection']['passed'] and not report['confirmation']['passed']
    assert report['confirmation']['candidate']['false_wet']==1
    from ecodata.algorithms.precipitation_response import enforce_response
    gate = dict(recommended=True)
    enforce_response(gate,candidate,background,[ref[:3],ref[3:]],'rainfall')
    assert not gate['recommended'] and gate['status']=='PRECIPITATION_OCCURRENCE_DEGRADED'
    assert gate['precipitation_response']==report


@pytest.mark.parametrize('scenario',SCENARIOS)
def test_field_distortion_preserves_zeros_shape_and_bounds(scenario):
    data=np.arange(2*4*6*7).reshape(2,4,6,7)
    a=distort(data,scenario,strength=.3,seed=77)
    assert a.shape==data.shape and np.all(a>=0) and np.all(a[data==0]==0)
    assert np.array_equal(a,distort(data,scenario,strength=.3,seed=77))
    assert np.all(abs(a-data)<=.300001*data)
    if scenario=='vertical':
        assert np.all(a[:,-1]>data[:,-1]) and np.all(a[:,0]<=data[:,0])


def test_smooth_ratio_uses_only_retained_positive_pairs_and_keeps_zero():
    from ecodata.algorithms.spatial_selection_protocol import smooth_ratio
    x,y=np.meshgrid(np.arange(4.),np.arange(4.))
    xy=np.column_stack([x.ravel(),y.ravel()])
    query=np.vstack([xy, [1.5,1.5], [2.,1.]])
    source=np.full((1,len(query)),2.)
    source[0,-1]=0.
    ratios=(xy[:,0]*.1-xy[:,1]*.2)[None,:]
    corrected=smooth_ratio(source,query,xy,source[:,:16],ratios)
    np.testing.assert_allclose(corrected[0,:16],2*np.exp(ratios[0]))
    assert np.isclose(corrected[0,16],2*np.exp(-.15))
    assert corrected[0,17]==0.
    with pytest.raises(ValueError,match='Insufficient'):
        smooth_ratio(source,query,xy[:3],source[:,:3],ratios[:,:3])


def test_directional_holdout_never_splits_a_coordinate_band():
    x,y=np.meshgrid(range(12),range(12))
    frame=pd.DataFrame(dict(station_id=np.arange(x.size).astype(str),longitude=x.ravel(),latitude=y.ravel()))
    for target,axis in [([[20,6]],'longitude'),([[5,-10]],'latitude')]:
        plan=split_locations(frame,23,target_xy=target)
        for train,held in plan['folds']:
            by_id=frame.set_index('station_id')
            assert set(by_id.loc[train,axis]).isdisjoint(by_id.loc[held,axis])


def test_distance_control_rejects_single_region_lucky_gain():
    from ecodata.algorithms.spatial_selection_protocol import stable_distance_control
    def row(key, errors):
        blocks=[dict(region=i,metrics=dict(RMSE=e)) for i,e in enumerate(errors)]
        return dict(key=key,metrics=dict(objective=np.mean(errors)),algorithm_nodes=2,
                    blocked_validation=dict(blocks=blocks))
    base=row('default',[5,5,5])
    lucky=row('unstable',[1,6,6])
    stable=row('stable',[4.7,4.8,4.9])
    assert stable_distance_control([lucky,base],'default')=='default'
    assert stable_distance_control([lucky,stable,base],'default')=='stable'


def test_one_shot_distance_veto_requires_both_metrics_on_complete_support():
    from ecodata.algorithms.spatial_selection_protocol import confirmed_distance_control
    def scheme(rmse,mae,n=8):
        return dict(status='PASS',metrics=dict(RMSE=rmse,MAE=mae,count=n))
    pair=dict(station_control=scheme(4,3))
    assert not confirmed_distance_control(pair)
    for row in [scheme(3,3.1),scheme(4,2),scheme(3,2,7)]:
        assert not confirmed_distance_control(dict(pair,bounded_control=row))
    assert confirmed_distance_control(dict(pair,bounded_control=scheme(3,2)))
