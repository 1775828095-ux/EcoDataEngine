"""Whole earlier UTC rain seasons and same sparse bounded nearest, not opaque coefficients."""
from dataclasses import replace
import json
import numpy as np
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch029_grid_gap_qdm import data,opts,VAR
import test_batch029_grid_gap_qdm as shared
from test_batch043_cubic_qdm_actual_history import context

A='reconstruction.grid_gap_nearest';B='bias.prior_series_monthly_ratio'
KEY='bounded_grid_gap_nearest_monthly_rain'

def make():
    h=data('2021-01-01',365,'historical_simulation').assign_attrs(source_role='simulation')
    a=data('2025-02-01',42,'application').assign_attrs(source_role='simulation')
    o=data('2021-01-01',365,'historical_simulation')
    o.attrs.update(source_id='prior-independent-native-measured-rain',source_role='measured',
        ecodata_resource_role='training_reference',ecodata_resource_provenance='measured')
    hold=data('2025-02-01',42,'application')
    hold.attrs.update(source_id='protected-independent-native-rain',source_role='independent_validation',split='holdout')
    for j,d in enumerate((h,a,o,hold)):
        k=np.arange(len(d.time))[:,None,None];iy,ix=np.indices(d[VAR].shape[-2:])
        d[VAR].values[:]=4.5+.05*(k%31)+.31*iy+.27*ix+.61*np.sin(.21*k+.18*j)+.05*j*ix
        d[VAR].attrs.update(units='mm/day',physical_variable='precipitation_amount',standard_name='precipitation_amount',temporal_semantics='accumulation',
            physical_definition='Accumulated liquid equivalent over each actual midnight-to-midnight UTC day at native centres')
    for ds,holes in ((a,[4,7,12,19,33,39]),(h,[11,53,88,142,175,298])):
        ds[VAR].values[holes,2,2]=np.nan
    return a,h,o,hold

def stored(source="source:0",replay=True):
    return graph(('A',A,[source],opts),('B',B,['A'],dict(replay_training_prefix=True) if replay else {}))

def test_actual_011_one_complete_earlier_year_exact_same_nearest_refit_count_and_both_independent_roles():
    app,h,o,_=make()
    g=stored()
    a_only=dict(nodes=g['nodes'][:1],output='A')
    earlier=run(context(h),a_only).data.dataset
    current=run(context(app),a_only).data.dataset
    p=dict(prior_resources=dict(historical_simulation=h,training_reference=o))
    r=run(context(app,p),g);d=r.data.dataset
    audit=r.report['resource_preparation']['prior_graph_replay']
    assert audit[KEY]['actual_historical_utc_days']==365 and audit[KEY]['complete_historical_calendar_years']==1
    assert audit[KEY]['earlier_recovered_cells']==audit[KEY]['application_recovered_cells']==6
    assert audit['historical_source_id']!=audit['observed_source_id'] and not audit['used_application_values_for_fitting']
    np.testing.assert_array_equal(earlier.time_bounds,o.time_bounds)
    ratio=o[VAR].groupby('time.month').sum()/earlier[VAR].groupby('time.month').sum()
    np.testing.assert_allclose(d[VAR],current[VAR].groupby('time.month')*ratio,atol=1.e-9)
    altered=app.copy(deep=True);altered[VAR].values[7,1:4,1:4]+=.72
    res=run(context(altered,p),g).data.dataset
    delta=float((res[VAR]-d[VAR]).values[7,2,2]);assert delta>.6
    np.testing.assert_array_equal(d.time_bounds,app.time_bounds)
    np.testing.assert_array_equal(d.grid_gap_recovered,np.isnan(app[VAR]))
    netcdf(d,VAR)
    stale=xr.Dataset(dict(monthly_ratio=ratio),attrs=dict(calibration_source_id=app.attrs['source_id'],
         replay_grid_support='exact_post_transform',training_end=str(h.time.values[-1]),unit='mm/day'))
    with pytest.raises(ValueError,match='actual same-prefix earlier'):
        run(context(app,dict(fitted_state=stale)),stored(replay=False))
    print(json.dumps(dict(case=11,verdict='N',complete_earlier_UTC_rain_days=365,actual_later_days=len(d.time),
        only_A_moves_B_original_repaired_rain_mm_day=delta,NC=True)))

@pytest.mark.parametrize('bad,why',[('partial','complete earlier UTC calendar years'),('held','Protected|train'),
    ('negative','nonnegative rain supports'),('shift','coordinates differ|spatial')])
def test_monthly_recipe_does_not_guess_seasons_units_or_roles(bad,why):
    a,h,o,_=make()
    if bad=='partial':h,o=(d.isel(time=slice(1,None)) for d in (h,o))
    if bad=='held':o.attrs['split']='holdout'
    if bad=='negative':o[VAR].values[7,2,2]=-.04
    if bad=='shift':o=o.assign_coords(lon=o.lon+.008)
    with pytest.raises(ValueError,match=why):
        run(context(a,dict(prior_resources=dict(historical_simulation=h,training_reference=o))),stored())

def test_ordinary_011_scanner_links_exact_prior_and_uses_locked_reference_only_for_final(tmp_path,monkeypatch):
    monkeypatch.setattr(shared,'specimen',make)
    monkeypatch.setattr(shared,'chain',stored)
    monkeypatch.setattr(shared,'context',context)
    from ecodata.desktop import recommendations
    original=recommendations.make_field_workflow_protocol
    def require_rain(inventory,fields,conditions,approved):
        return original(inventory,fields,dict(conditions,target_unit='mm/day'),approved)
    monkeypatch.setattr(recommendations,'make_field_workflow_protocol',require_rain)
    shared.test_029_059_scanner_automatically_replays_earlier_gap_and_scores_independent_locked_days(tmp_path,KEY)
