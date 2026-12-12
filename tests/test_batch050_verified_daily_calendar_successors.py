"""Scoped receivers of one real UTC day reconstructed from an earlier measured calendar."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.calendar_site_fallback import public_donor_index
from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_batch035_native_daily_station_successors import node, run, V
from test_batch049_measured_calendar_month_recovery import A, inputs


def apply_context(c, **constraints):
    return replace(c, model_constraints=constraints)


def with_parameters(c, **parameters):
    return replace(c, parameters={**c.parameters, **parameters})


def a_input():
    return node('a', A, 'source:0')


def xclim(**p):
    return node('b', 'temporal.xclim_statistics', 'a',
                **{'target_frequency': 'MS', 'statistic': 'accumulation',
                   'temporal_semantics': 'rate', **p})


def assert_roundtrip(ds, *variables):
    with xr.open_dataset(BytesIO(ds.to_netcdf())) as nc:
        for v in variables:
            np.testing.assert_array_equal(nc[v].values, ds[v].values)


def dated_gap(app):
    return pd.Timestamp(app.time.values[np.flatnonzero(app[V].isnull().values.ravel())[0]])


def test_xclim_uses_only_actual_complete_prior_fill_and_preserves_distinct_modeled_days():
    app, _, c = inputs()
    same, _, d = inputs(.29)
    xr.testing.assert_identical(app, same)
    out = run(c, a_input(), xclim())
    alt = run(d, a_input(), xclim())
    assert out[V].attrs['units'] == 'mm' and out[V].attrs['source_role'] == 'model_estimate'
    assert out[V].attrs['source_station_filled_utc_days'] == 'daily_month_mean_filled_utc_day'
    assert 'recovery_mask' not in out[V].attrs
    assert out.daily_month_mean_estimated_day_count.item() == 1 and out.daily_month_mean_retained_day_count.item() == 28
    assert out.daily_month_mean_filled_utc_day.values[0] == dated_gap(app)
    assert out.contributing_sample_count.item() == 29 and out.time.attrs['time_basis'] == 'UTC'
    assert (alt[V] - out[V]).item() == pytest.approx(.29)
    assert_roundtrip(out,V,'time_bounds','daily_month_mean_filled_utc_day','daily_month_mean_estimated_day_count')


@pytest.mark.parametrize("fault",["partial","hourly","pretend-total","wrong-output","held","wrong-clock","split-rows"])
def test_calendar_xclim_refuses_fake_support_missing_days_or_untrusted_scope(fault):
    app, ref, c = inputs()
    b = xclim()
    if fault == "partial":
        c=replace(c,sources=(EcoDataBundle(app.isel(time=slice(1,None))),))
    elif fault == "hourly":
        b=xclim(target_frequency='h')
    elif fault == "pretend-total":
        b=xclim(statistic='sum', temporal_semantics='interval_total')
    elif fault == "wrong-output":
        c=apply_context(c,output_unit='mm/day')
    elif fault == "held":
        c=with_parameters(c,prior_resources={'training_reference':ref.assign_attrs(split='holdout')})
    elif fault == "wrong-clock":
        app.time.attrs['timezone']='America/Los_Angeles'
    elif fault == "split-rows":
        app['split']=('time',np.where(app.time.dt.day.values==9,'holdout','development'))
    with pytest.raises((DAGError, ValueError),match='UTC calendar|complete earlier|complete.*period|cover every requested period|bound|protected'):
        run(c,a_input(),b)


def nearest():
    return node('b','temporal.raster_nearest','a')


def test_nearest_same_utc_exact_subset_changes_selected_estimate_preserves_mask():
    app,_,cx=inputs();_,_,cy=inputs(.31)
    t=dated_gap(app)
    c,d=[with_parameters(apply_context(k,output_unit='mm/day'),raster_target_times=[str(t),str(t+pd.Timedelta(days=1))]) for k in (cx,cy)]
    out=run(c,a_input(),nearest());alt=run(d,a_input(),nearest())
    np.testing.assert_allclose((alt[V]-out[V]).values.ravel(),[.31,0.],rtol=0,atol=1e-10)
    np.testing.assert_array_equal(out[V+'__recovered'].values.ravel(),[1,0])
    np.testing.assert_array_equal(out.time_bounds,app.time_bounds.sel(time=out.time))
    assert_roundtrip(out,V,'time_bounds',V+'__recovered')
    shift=with_parameters(c,raster_target_times=[str(t+pd.Timedelta(hours=6))])
    with pytest.raises(DAGError,match='cannot move an interval'):
        run(shift,a_input(),nearest())
    skip=with_parameters(c,raster_target_times=[str(pd.Timestamp(i)) for i in app.time.values])
    with pytest.raises(DAGError) as e:run(skip,a_input(),nearest())
    assert e.value.details['no_operation']['reason_code']=='CALENDAR_RECOVERY_ALREADY_AT_REQUESTED_EXACT_DAILY_UTC'


def test_nonnegative_no_duplicate_when_bounded_actual_estimates_are_already_nonnegative():
    app,_,c=inputs()
    c=apply_context(c,nonnegative=True)
    b=node('b','constraint.series_nonnegative','a')
    with pytest.raises(DAGError) as err:run(c,a_input(),b)
    assert err.value.details['no_operation']['reason_code']=='VERIFIED_CALENDAR_DAY_RAIN_ALREADY_NONNEGATIVE'
    bad=app.copy(deep=True); bad[V].values[5,0,0]=-.4
    raw=replace(c,sources=(EcoDataBundle(bad),))
    direct=run(raw,dict(b,parents=['source:0']))
    assert direct[V].values[5,0,0]==0.


def fallback_fixture(delta=0.):
    app,ref,c=inputs(delta)
    primary=app.copy(deep=True)
    primary[V].values[:,0,0]=np.where(app[V].isnull().values.ravel(),np.nan,.17)
    for ds in (app,primary,ref):
        ds[V].attrs['physical_definition']='rainfall depth at the actual surveyed location per exact UTC day'
    primary=primary.assign_attrs(source_id='independent-model-primary-input')
    c=apply_context(replace(c,sources=(EcoDataBundle(app),EcoDataBundle(primary))),output_unit='mm/day')
    return app,primary,ref,c


def b_fallback(p=0):
    order=['source:1','a'] if p==0 else ['a','source:1']
    return dict(node('b','fusion.series_missing_fallback','a',primary_index=p),parents=order)


@pytest.mark.parametrize('p',[0,1])
def test_a_monthly_donor_actually_fills_new_B_day_in_an_independent_modeled_station_series(p):
    app,pr,_,c=fallback_fixture();_,_,_,d=fallback_fixture(.35)
    before=run(c,a_input(),b_fallback(p));after=run(d,a_input(),b_fallback(p))
    mask=app[V].isnull().values
    np.testing.assert_allclose((after[V]-before[V]).values[mask],[.35],rtol=0,atol=1e-10)
    np.testing.assert_array_equal(before[V].values[~mask],pr[V].values[~mask])
    np.testing.assert_array_equal(before.modeled_calendar_estimated_day.values.astype(bool),mask)
    np.testing.assert_array_equal(before.modeled_calendar_fallback,before.modeled_calendar_estimated_day)
    assert before[V].attrs['source_role']=='model_estimate'
    assert_roundtrip(before,V,'time_bounds','modeled_calendar_estimated_day')
    graph={'nodes':[a_input(),b_fallback(p)],'output':'b'}
    assert public_donor_index(graph)==0
    # Test route detection with the donor and peer raw field order inverted.
    graph['nodes']=[dict(a_input(),parents=['source:1']),
                    dict(b_fallback(p),parents=['source:0','a'] if p==0 else ['a','source:0'])]
    assert public_donor_index(graph)==1
    graph['nodes'].append(node('unrelated','bridge.select_time','source:1',timestamps=['2024-02-02']))
    assert public_donor_index(graph) is None


@pytest.mark.parametrize("fault",["protected","measured","same-source","wrong-definition","wrong-station","wrong-UTC","no-prior"])
def test_modeled_calendar_donor_never_claims_measurement_or_uses_an_unrelated_primary(fault):
    app,pr,ref,c=fallback_fixture()
    if fault=="protected":pr.attrs['split']='holdout'
    elif fault=="measured":pr.attrs['source_role']=pr[V].attrs['source_role']='measured'
    elif fault=="same-source":pr.attrs['source_id']=app.attrs['source_id']
    elif fault=="wrong-definition":pr[V].attrs['physical_definition']='different interval precipitation quantity'
    elif fault=="wrong-station":pr.attrs['station_id']='another-station'
    elif fault=="wrong-UTC":pr.time_bounds.values[:]+=np.timedelta64(12,'h')
    elif fault=="no-prior":c=with_parameters(c,prior_resources={})
    c=replace(c,sources=(c.sources[0],EcoDataBundle(pr)))
    with pytest.raises(DAGError,match='evaluat|protected|modeled|distinct|nonnegative physical|same station|same declared time|independent measured'):
        run(c,a_input(),b_fallback())
