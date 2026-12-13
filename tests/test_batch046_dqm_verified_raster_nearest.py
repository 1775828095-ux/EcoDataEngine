"""Prior distribution DQM must use the true matching raster nearest sampling clock."""
from dataclasses import replace
import json
import numpy as np
import pandas as pd
import pytest

from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch027_affine_and_eqm_physical_routes import physical_grid,VAR
from test_batch031_qdm_exact_raster_clock import with_targets,bound_two,independently_measured_halfhour

A=('A','temporal.raster_nearest',['source:0'],{})
B=('B','bias.xsdba_dqm',['A'],dict(nquantiles=10))

def data(start,n,*,instant=True):
    d=physical_grid(start,n,instantaneous=instant)
    for j in ('lat','lon'):
        c=d[j].values
        ends=np.r_[c[0]-(c[1]-c[0])/2, (c[1:]+c[:-1])/2, c[-1]+(c[-1]-c[-2])/2]
        d[j+'_bounds']=((j,'edge'),np.c_[ends[:-1],ends[1:]])
        d[j].attrs['bounds']=j+'_bounds'
    return d

def targets(ds):
    return ds.time.values[:-1]+np.timedelta64(30,'m')

def test_027_true_exact_earlier_nearest_same_phase_independent_DQM():
    app=data('2025-01-01',41);h=data('2022-01-01',93)
    o=independently_measured_halfhour(h)
    past=run(with_targets(h,targets(h)),graph(A)).data.dataset
    np.testing.assert_array_equal(past[VAR],h[VAR].values[:-1])
    past.time.attrs.setdefault('timezone','UTC')
    c=with_targets(app,targets(app));p=bound_two(app,past,o)
    c=replace(c,parameters=dict(c.parameters,**p))
    out=run(c,graph(A,B)).data.dataset
    assert out.attrs['bias_adjustment_applied']==B[1] and 'time_bounds' not in out
    np.testing.assert_array_equal(out.time,targets(app))
    modified=app.copy(deep=True);modified[VAR].values[5,2,2]+=.73
    moved=run(replace(c,sources=(EcoDataBundle(modified),)),graph(A,B)).data.dataset
    delta=float((moved[VAR]-out[VAR]).values[5,2,2]);assert abs(delta)>.3
    netcdf(out,VAR)
    print(json.dumps(dict(case=27,verdict='N',earlier_actual_half_hour_phase_pairs=len(past.time),current_actual_genuine_half_hours=len(out.time),
                          only_A_real_nearest_bracketing_donor_changes_B_K=delta,NC=True)))

@pytest.mark.parametrize('fault,reason',[('old_hour','same interpolated UTC cadence and phase'),
    ('shift_interval','instantaneous UTC values|cannot move an interval'),('outside','bracketing all requested instants')])
def test_027_DQM_cannot_use_old_clock_moved_interval_or_extrapolated_endpoint(fault,reason):
    app=data('2025-01-01',41,instant=fault!='shift_interval')
    hist=data('2022-01-01',93,instant=fault!='shift_interval')
    truth=physical_grid('2022-01-01',93,reference=True,instantaneous=fault!='shift_interval')
    request=targets(app)
    if fault=='outside':request=request+np.timedelta64(1,'h')
    c=with_targets(app,request)
    with pytest.raises(ValueError,match=reason):
        run(replace(c,parameters=dict(c.parameters,**bound_two(app,hist,truth))),graph(A,B))


def test_exact_existing_utc_interval_selection_is_not_promoted_to_new_instant():
    app=data('2025-01-01',41,instant=False)
    h=data('2022-01-01',93,instant=False)
    o=physical_grid('2022-01-01',93,reference=True)
    wanted=app.time.values[3:36]
    c=with_targets(app,wanted)
    outcome=run(replace(c,parameters=dict(c.parameters,**bound_two(app,h,o))),graph(A,B)).data.dataset
    assert outcome.attrs['bias_adjustment_applied']==B[1] and outcome[VAR].attrs['temporal_semantics']=='interval_mean'
    np.testing.assert_array_equal(outcome.time_bounds,app.time_bounds.values[3:36])
    np.testing.assert_array_equal(outcome.time,wanted)
