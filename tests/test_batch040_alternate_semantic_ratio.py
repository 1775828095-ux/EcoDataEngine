"""Equivalent semantic alias fits a new ratio only from independently earlier true days."""
from dataclasses import replace
import json
import numpy as np
import pytest
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch030_half_day_station_prior_ratio import source,context,VAR

A=('day','temporal.semantic',['source:0'],{'target_time_frequency':'1D'})
B=('ratio','bias.prior_series_ratio',['day'],{'replay_training_prefix':True})

def test_074_legacy_alias_replays_original_independent_two_half_day_precipitation_pairs():
    a=source('2025-07-01',43,'application')
    h=source('2022-04-01',96,'historical_simulation')
    o=source('2022-04-01',96,'training_reference')
    c=context(a,h,o)
    out=run(c,graph(A,B))
    ds=out.data.dataset
    proof=out.report['resource_preparation']['prior_graph_replay']
    assert proof['replayed_both_independent_inputs'] and proof['training_records']==96
    assert proof['historical_source_id']!=proof['observed_source_id']
    ratio=float(o[VAR].sum()/h[VAR].sum())
    np.testing.assert_allclose(ds[VAR],ratio*a[VAR].values.reshape(-1,2).sum(1),atol=1.e-10,rtol=0)
    np.testing.assert_array_equal(ds.time_bounds,np.column_stack((a.time_bounds.values[::2,0],a.time_bounds.values[1::2,1])))
    v=a.copy(deep=True);v[VAR].values[19]+=.85
    move=run(replace(c,sources=(EcoDataBundle(v),)),graph(A,B)).data.dataset
    d=(move[VAR]-ds[VAR]).values;np.testing.assert_allclose(d,np.eye(43)[9]*ratio*.85,atol=1.e-10,rtol=0)
    assert ds[VAR].attrs['spatial_semantics']=='point_estimate' and ds.lat==a.lat and ds.lon==a.lon
    netcdf(ds,VAR)
    print(json.dumps(dict(case=74,earlier_independent_native_halves=192,later_UTC_days=43,A_only_day_B_mm=d[9],netcdf=True)))

@pytest.mark.parametrize('fault,reason',[('missing','complete pairs'),('protected','Protected|train'),
    ('site','different physical station|same station'),('fake_rate','not a rate|matching units')])
def test_074_alias_specific_different_station_protected_or_invalid_depth_refused(fault,reason):
    a=source('2025-07-01',43,'application')
    h=source('2022-04-01',96,'historical_simulation')
    o=source('2022-04-01',96,'training_reference')
    if fault=='missing':h=h.isel(time=slice(1,None))
    if fault=='protected':o.attrs['split']='holdout'
    if fault=='site':o=o.assign_coords(lon=o.lon+.01)
    if fault=='fake_rate':h[VAR].attrs['units']='mm/day'
    with pytest.raises(ValueError,match=reason):run(context(a,h,o),graph(A,B))

def test_074_desktop_scans_original_roles_and_scores_independently_locked_same_station(tmp_path,monkeypatch):
    import test_batch030_half_day_station_prior_ratio as shared
    monkeypatch.setattr(shared,'A','temporal.semantic')
    shared.test_054_scanner_locked_acceptance_keeps_exact_station_without_manual_binding(tmp_path,None)
