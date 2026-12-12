"""B45 verified genuine prior DQM hours and days; no raster relabeling."""
from dataclasses import replace
import json
import numpy as np
import pytest
from scipy.ndimage import median_filter

from ecodata.core.schemas import EcoDataBundle
from ecodata.core.exceptions import ValidationError
from test_batch021_history_output_directions import graph, netcdf, run
from test_batch027_affine_and_eqm_physical_routes import VAR, physical_grid, pair
from test_batch031_qdm_exact_raster_clock import (LINEAR, with_targets, bound_two, midpoints,
                                                 independently_measured_halfhour)
from test_raster_pchip_scoped_interval import ctx
from test_batch041_daily_scaling_median import scenario

DQM='bias.xsdba_dqm'
A=('A',DQM,['source:0'],dict(nquantiles=10))
SP=('B','spatial.median_filter',['A'],{})
SEM=('B','temporal.semantic_resample',['A'],{'target_time_frequency':'6h'})
LA=('A',LINEAR,['source:0'],{})
LB=('B',DQM,['A'],dict(nquantiles=10))

def change(c,d):
    return replace(c,sources=(EcoDataBundle(d),))

def write(**items):
    print(json.dumps(items,default=str))

def median_context(c,old,observed):
    for d in (old,observed):d.attrs["split"]="train"
    return replace(c,parameters=dict(c.parameters,prior_resources=dict(historical_simulation=old,training_reference=observed)))

def test_actual_074_dqm_then_spatial_median_uses_real_earlier_same_observed_daily_means():
    app,old,observed,c=scenario()
    c=median_context(c,old,observed)
    front=run(c,graph(A)).data.dataset
    out=run(c,graph(A,SP)).data.dataset
    np.testing.assert_allclose(out[VAR],median_filter(front[VAR].values,size=(1,3,3),mode='reflect'),atol=1.e-10,rtol=0)
    np.testing.assert_array_equal(out.time_bounds,app.time_bounds)
    changed=app.copy(deep=True);changed[VAR].values[4,2:5,2:5]+=.72
    shifted=run(change(c,changed),graph(A,SP)).data.dataset
    delta=float((shifted[VAR]-out[VAR]).values[4,3,3]);assert abs(delta)>.15
    netcdf(out,VAR)
    write(case=74,verdict='N',native_earlier_paired_days=len(old.time),actual_later_days=len(app.time),A_alone_changes_real_B_K=delta,NC=True)

@pytest.mark.parametrize('fault,reason',[('bad_window','midnight-to-midnight'),('not_finite','finite contiguous'),('not_grid','time_series|rectilinear|空间坐标'),('past_wrong_hour','midnight-to-midnight|bounds overlap'),('wrong_native','actual fitted earlier')])
def test_074_reject_unmeasured_daily_window_holes_or_station_scalar(fault,reason):
    app,old,observed,c=scenario()
    if fault=='bad_window':app.time_bounds.values[2]+=np.timedelta64(1,'h')
    if fault=='not_finite':app[VAR].values[4,2,2]=np.nan
    if fault=='not_grid':
        app,old,observed=(d.isel(lat=2,lon=2,drop=True) for d in (app,old,observed))
        c=replace(c,parameters=pair(app,old,observed))
    c=median_context(c,old,observed)
    if fault=='past_wrong_hour':observed.time_bounds.values[2]+=np.timedelta64(1,'h')
    if fault=='wrong_native':c.parameters['historical_simulation']=c.parameters['historical_simulation']+.3
    with pytest.raises((ValueError,ValidationError),match=reason):
        run(change(c,app),graph(A,SP))

def test_actual_083_raster_linear_to_DQM_uses_actual_same_early_native_half_hour_replay():
    app=physical_grid('2025-07-01',49,instantaneous=True)
    h=physical_grid('2022-06-01',96,instantaneous=True)
    o=independently_measured_halfhour(h)
    historical=run(with_targets(h,midpoints(h)),graph(LA)).data.dataset
    assert h.attrs['source_id']==historical.attrs['source_id']==app.attrs['source_id']!=o.attrs['source_id']
    target=midpoints(app);c=with_targets(app,target)
    np.testing.assert_allclose(historical[VAR],.5*(h[VAR].values[1:]+h[VAR].values[:-1]),atol=1.e-10,rtol=0)
    historical.time.attrs.setdefault('timezone','UTC')
    c=replace(c,parameters=dict(c.parameters,**bound_two(app,historical,o)))
    out=run(c,graph(LA,LB)).data.dataset
    source=run(c,graph(LA)).data.dataset
    expected=run(change(c,source),graph(('B',DQM,['source:0'],dict(nquantiles=10)))).data.dataset
    np.testing.assert_allclose(out[VAR],expected[VAR],atol=1.e-9,rtol=0)
    assert out.attrs['bias_adjustment_applied']==DQM and 'time_bounds' not in out
    np.testing.assert_array_equal(out.time,target)
    d=app.copy(deep=True);d[VAR].values[7,2,3]+=.73
    revised=run(change(c,d),graph(LA,LB)).data.dataset
    moved=(revised[VAR]-out[VAR]).values;delta=float(moved[6,2,3]);assert abs(delta)>.15
    assert set(tuple(q[1:]) for q in np.argwhere(abs(moved)>1.e-9))=={(2,3)}
    netcdf(out,VAR)
    write(case=83,verdict='N',actual_matched_earlier_half_hours=len(historical.time),later_genuine_instants=len(out.time),
          A_only_bracketing_anchor_reaches_B_K=delta,NC=True)

@pytest.mark.parametrize('fault,reason',[('old_raw','same interpolated UTC cadence and phase'),
    ('interval','true instantaneous UTC values'),('held','explicitly marked split=train'),('outside','anchors bracketing')])
def test_083_wrong_old_phase_moved_interval_holdout_and_outside_refused(fault,reason):
    instant=fault!='interval'
    app=physical_grid('2025-07-01',49,instantaneous=instant)
    h=physical_grid('2022-06-01',96,instantaneous=instant)
    o=physical_grid('2022-06-01',96,reference=True,instantaneous=instant)
    target=midpoints(app)
    if fault=='held':
        o=independently_measured_halfhour(h)
        h=run(with_targets(h,midpoints(h)),graph(LA)).data.dataset
        h.time.attrs.setdefault('timezone','UTC')
    if fault=='outside':target=target+np.timedelta64(1,'h')
    prep=bound_two(app,h,o)
    if fault=='held':prep['training_reference'].attrs['split']='holdout'
    c=with_targets(app,target)
    with pytest.raises(ValueError,match=reason):
        run(replace(c,parameters=dict(c.parameters,**prep)),graph(LA,LB))

def test_actual_085_dqm_to_true_semantic_resample_from_matched_earlier_hourly_units():
    old=physical_grid('2022-06-01',240)
    obs=physical_grid('2022-06-01',240,reference=True)
    app=physical_grid('2025-07-01',48)
    c=replace(ctx(app),parameters=pair(app,old,obs))
    parent=run(c,graph(A)).data.dataset
    y=run(c,graph(A,SEM)).data.dataset
    edges=app.time_bounds.values.reshape(8,6,2)
    np.testing.assert_array_equal(y.time_bounds,np.column_stack((edges[:,0,0],edges[:,-1,1])))
    np.testing.assert_allclose(y[VAR],parent[VAR].values.reshape((8,6,*app[VAR].shape[-2:])).mean(axis=1),atol=1.e-10,rtol=0)
    perturb=app.copy(deep=True);perturb[VAR].values[7,3,3]+=.83
    d=run(change(c,perturb),graph(A,SEM)).data.dataset[VAR]-y[VAR]
    assert d.values[1,3,3]>.05 and {tuple(q[1:]) for q in np.argwhere(abs(d.values)>1.e-10)}=={(3,3)}
    p=pair(app,old,obs);p['training_reference'].attrs['split']='holdout'
    with pytest.raises(ValueError,match='marked split=train'):
        run(replace(c,parameters=p),graph(A,SEM))
    netcdf(y,VAR)
    write(case=85,verdict='N',actual_earlier_hour_pairs=240,actual_48_hours_to_8_disjoint_6h_windows=True,
          A_donor_changes_fresh_6h_mean_K=float(d.values[1,3,3]),NC=True)
