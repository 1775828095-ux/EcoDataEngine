from types import SimpleNamespace

import pandas as pd

from ecodata.desktop import shared_samples, station_recommendation as station
from ecodata.desktop.windowed_grid_recipe import held_grid


def frame(hours, *, cell=1):
    time = pd.Timestamp('2024-01-01') + pd.to_timedelta(hours, unit='h')
    return pd.DataFrame(dict(time=time, grid_time=time, station='A', native_t=hours,
                             native_y=cell, native_x=1, background=280., observed=281.,
                             matched_observations=1))


def test_shared_evidence_is_identical_for_tasks_and_never_supplemented_twice(monkeypatch):
    field = dict(name='temp', unit='K')
    scan = dict(rows=[dict(name='temp.nc', fields=[field])],
                station_reserved_fields={(0,'temp',None,None)})
    a, b = (dict(id=i + ':fusion', candidate=i, operation='fusion',
                 context={'fields':['D1.F1'], 'pair_details':[{'id':'D1.F1'}]}) for i in ('C1','C2'))
    bound = {('C1','fusion'):dict(route='windowed_grid_recipe', window_graph_inputs=[0,1],
                                  locked_holdout={'times':[(1,1),(80,80)], 'window':[0,0,2,2]}),
             ('C2','fusion'):dict(route='station_grid', grid_index=0, unit='K', obs_unit='K',
                                  locked_holdout={'groups':['A']})}
    trial = station.Trial(frame(range(80)), frame([80]), frame([81]), {})
    monkeypatch.setattr(station,'reserve_trial',lambda *_:(trial,station.TIME_METHODS))
    shared_samples.attach_shared_samples(scan,bound,[a,b])
    first, second = (t['context']['pair_details'][0]['perturbed_samples'] for t in (a,b))
    assert len(first) == 48 and first == second
    ledger = scan['shared_sample_registry']['D1.F1']
    assert len(set(ledger['development'])) == 64
    assert not {1,80,81}.intersection(k[0] for k in ledger['development'])
    extra = shared_samples.additional_samples(scan,0,field,'C1:fusion')
    assert len(extra['perturbed_samples']) == 16
    assert shared_samples.additional_samples(scan,0,field,'C2:fusion')['status']=='unavailable'
    remaining = shared_samples.independent_station_rows(frame(range(82)), bound['C2','fusion'])
    assert len(remaining)==18
    assert set(remaining.native_t).issuperset({1,80,81})


def test_grid_topup_before_scoring_does_not_reuse_interpolation_input():
    grid=SimpleNamespace(times=range(5),holdout_time=4,outbound={},sampling_axis='time')
    times=[(0,0),(1,1),(2,2),(3,(3,4,.5)),(4,4)]
    assert held_grid(grid,grid,None,times,allow_topup=True)[1]==[(2,2),(4,4)]
    assert held_grid(grid,grid,None,times)[1]==[(4,4)]


def test_station_supplement_uses_later_independent_support(monkeypatch):
    # Initial clocks each belong to a different station; the target station only arrives later.
    data=frame(range(23))
    data.loc[:10,'station']=[str(i) for i in range(11)]
    rows=dict.fromkeys(station.TIME_METHODS,data)
    monkeypatch.setattr(station,'matched_rows',lambda *_:rows)
    assert not station.reserve_trial({}, {})[1]
    task={'shared_sample_partition':True}
    trial,methods=station.reserve_trial({},task)
    assert methods and task['prospective_resampling']['formal']>=station.MIN_FORMAL
    assert trial.training.grid_time.max()<trial.development.grid_time.min()
    assert trial.development.grid_time.max()<trial.formal.grid_time.min()


def test_bulk_repartition_preserves_safe_training_and_seals_late_exposures():
    cohort=frame(range(16))
    for indices in ([0,1,2],[0,1,2,11,12],[0,2,8,9,10,11,12,13]):
        task={'shared_development_keys':{'grid':[(i,1,1) for i in indices]}}
        kept=shared_samples.independent_station_rows(cohort,task,keep_training=True)
        assert 0 in set(kept.native_t)
        assert not set(kept.iloc[len(kept)//2:].native_t).intersection(indices)


def test_stations_sharing_one_cell_cannot_select_on_another_stations_confirmation(monkeypatch):
    sites = pd.concat([frame(range(20)), frame(range(8, 28)).assign(station='B')], ignore_index=True)
    both = dict.fromkeys(station.TIME_METHODS, sites)
    monkeypatch.setattr(station, 'matched_rows', lambda *_: both)
    task = dict(route='station_grid', action='fusion', recipe_steps=[[m] for m in both],
                table_index=0, table_name='obs', grid_index=1, grid_name='background')
    trial, _ = station.reserve_trial({}, task)
    plans = task['station_acceptance_plans']
    for key, plan in plans.items():
        if not plan['confirmation_sealed']:
            continue
        confirm = set(plan['times'][plan['split']['selection_end']:])
        for other in plans.values():
            assert confirm.isdisjoint(other['times'][:other['split']['selection_end']])
        assert confirm.isdisjoint(t.isoformat() for t in trial.formal.grid_time)
    assert plans['A']['confirmation_sealed']


def test_nearest_fitting_support_is_reserved_before_first_screen(monkeypatch):
    from ecodata.desktop import station_grid

    exact = frame(range(0, 48, 3))
    nearest = frame(range(48))
    nearest["time"] -= pd.Timedelta(minutes=5)
    rows = {station_grid.EXACT: exact, station_grid.NEAREST: nearest}
    monkeypatch.setattr(station, 'matched_rows', lambda *_: rows)
    task = dict(route='station_grid', action='fusion', recipe_steps=[[m] for m in rows],
                table_index=0, table_name='obs', grid_index=1, grid_name='background')
    trial, methods = station.reserve_trial({}, task)
    plan = next(iter(task['station_acceptance_plans'].values()))
    split = plan["split"]
    assert plan["pretrial_sampling"]["original_pairs"] == 16
    assert plan["pretrial_sampling"]["selected_pairs"] == 48
    assert (split["train_end"], sum(split["selection_counts"]), sum(split["confirmation_counts"])) == (24, 12, 12)
    assert plan["confirmation_sealed"]
    assert methods == (station_grid.NEAREST,)
    confirmation = set(plan['observation_times'][split['selection_end']:])
    screened = set(t for _, t in task["station_screening_score_keys"]["observation"])
    assert screened and not confirmation.intersection(screened)


def test_shared_protected_field_never_enters_numeric_pool(monkeypatch):
    field=dict(name='temp',unit='K',role='validation_reference')
    scan=dict(rows=[dict(fields=[field])],station_reserved_fields={(0,'temp',None,None)})
    tasks=[dict(id=c,candidate=c,operation='fusion',context=dict(fields=['D1.F1'],pair_details=[dict(id='D1.F1')]))
           for c in ('C1','C2')]
    gated={(c,'fusion'):dict(route='station_grid',grid_index=0) for c in ('C1','C2')}
    monkeypatch.setattr(station,'reserve_trial',lambda *_: (_ for _ in ()).throw(AssertionError('read protected field')))
    shared_samples.attach_shared_samples(scan,gated,tasks)
    assert all(not t['context']['pair_details'][0]['perturbed_samples'] for t in tasks)
    assert shared_samples.additional_samples(scan,0,field,'C1')['status']=='unavailable'


def test_followup_dispatches_by_required_sample_structure(monkeypatch):
    from ecodata.desktop import recommendations

    field = dict(name='temp', unit='K')
    table = dict(name='obs', unit='K')
    rows = pd.concat([frame(range(90), cell=cell).assign(
        station=str(cell), latitude=float(cell), longitude=100., background=275. + cell,
        observed=276. + cell) for cell in range(4)], ignore_index=True)
    trial = station.Trial(rows.loc[rows.native_t < 88], rows.loc[rows.native_t == 88],
                          rows.loc[rows.native_t == 89], {})
    execution = dict(grid_index=0, grid_name='temp', table_index=1, table_name='obs', unit='K')
    scan = dict(rows=[dict(fields=[field]), dict(fields=[table])],
                _station_evidence_trials={'C1': (execution, trial)})
    plan = dict(tasks=[dict(id='C1', context=dict(fields=['D1.F1', 'D2.F1']))])
    monkeypatch.setattr(recommendations, 'assert_current', lambda *_: None)

    def query(profile, target='D1.F1'):
        request = dict(task='C1', kind='numeric_samples', target=target, sample_profile=profile)
        return recommendations.requested_evidence(scan, plan, [request])[0]

    spatial = query('spatial_variation')
    assert spatial['status'] == 'available'
    assert all(group['relationship'] == 'same_time_different_locations' and
               max(group['samples']) - min(group['samples']) > 1 for group in spatial['sample_groups'])
    used = scan['_followup_sample_keys'][0, 'temp'].copy()
    assert len(used) <= 16 and max(key[0] for key in used) < 88
    for time in {key[0] for key in used}:
        assert len({key[1:] for key in used if key[0] == time}) >= 2
    temporal = query('temporal_sequence', 'D2.F1')
    assert temporal['status'] == 'available'
    assert all(group['relationship'] == 'same_location_chronological' for group in temporal['sample_groups'])
    assert query('spatial_variation', 'D3.F1')['status'] == 'outside_scope'
    second = query('spatial_variation')
    combined = scan['_followup_sample_keys'][0, 'temp']
    assert used <= combined and len(combined) <= 16
    if second['status'] == 'available':
        assert len(combined - used) == sum(len(group['samples']) for group in second['sample_groups'])
    else:
        assert combined == used

    scan['_followup_sample_keys'].clear()
    assert query('distribution')['status'] == 'available'


def test_spatial_followup_rejects_flat_or_unverified_support():
    field = dict(name='temp', unit='K')
    retained = frame(range(90))
    empty = retained.iloc[0:0]
    trial = station.Trial(retained, empty, empty, {})
    execution = dict(grid_index=0, grid_name='temp', table_index=1, table_name='obs', unit='K')
    scan = dict(rows=[dict(fields=[field])], _station_evidence_trials={'C1': (execution, trial)})
    result = shared_samples.station_followup(scan, 0, field, 'C1', 'spatial_variation')
    assert result == dict(status='unavailable', basis='no_unused_training_records_matching_profile')
    field['role'] = 'validation_reference'
    assert shared_samples.station_followup(scan, 0, field, 'C1', 'temporal_sequence')['basis'] == (
        'no_authorized_native_partition')



def test_followup_returns_whole_pairs_and_reserves_both_field_identities(monkeypatch):
    from ecodata.desktop import recommendations

    data = frame(range(86))
    data['background'] = data.native_t * 10.
    data['observed'] = data.background + 4.
    trial = station.Trial(data.iloc[:80], data.iloc[80:83], data.iloc[83:], {})
    execution = dict(grid_index=0, grid_name='temp', table_index=1, table_name='obs', unit='K')
    scan = dict(rows=[dict(fields=[dict(name='temp')]), dict(fields=[dict(name='obs')])],
                _station_evidence_trials={'C1': (execution, trial)})
    plan = dict(tasks=[dict(id='C1', context=dict(fields=['D1.F1', 'D2.F1']))])
    monkeypatch.setattr(recommendations, 'assert_current', lambda *_: None)
    request = dict(task='C1', kind='numeric_samples', target='D1.F1', sample_profile='paired_station_grid_history')
    reply, = recommendations.requested_evidence(scan, plan, [request])
    assert reply['status'] == 'available', reply
    assert len(reply['sample_pairs']) == 16
    assert all(3 < pair['observation'] - pair['grid'] < 5 for pair in reply['sample_pairs'])
    assert max(key[0] for key in scan['_followup_sample_keys'][0, 'temp']) < 80
    assert len(scan['_followup_sample_keys'][1, 'obs']) == 16
    assert recommendations.requested_evidence(scan, plan, [dict(request, target='D2.F1')])[0]['status'] == 'unavailable'


def test_fit_selection_uses_graph_minimum_and_keeps_other_stations_out():
    data = frame(range(19))
    data['time'] = data.grid_time
    trial = station.Trial(data.iloc[:3], data.iloc[16:17], data.iloc[17:], {})
    trial.fitting_history = {station.TIME_METHODS[0]: data.iloc[3:10],
                             station.TIME_METHODS[1]: pd.concat([data.iloc[10:13].assign(station='B'),
                                                                 data.iloc[13:16]])}
    option = dict(time_matching=station.TIME_METHODS[0], graph=dict(nodes=[dict(algorithm='bias.prior_series_affine')]))
    fitted = station.fit_graph_history(trial, trial.training, {}, option, trial.development, lambda *_: 12)
    assert set(fitted.station) == {'A'}
    assert len(fitted) == 12
    assert fitted.grid_time.max() < trial.development.grid_time.min()
    assert len(trial.training) == 3


def test_monthly_fit_selects_month_coverage_over_more_rows_in_latest_month():
    from ecodata.algorithms.station_partition import station_training_minimum

    data = frame(range(20))
    data['grid_time'] = list(pd.date_range('2023-01-01', periods=12, freq='MS')) + list(
        pd.date_range('2023-12-02', periods=8))
    data['time'] = data.grid_time
    trial = station.Trial(data.iloc[8:11], data.iloc[17:18], data.iloc[18:], {})
    trial.fitting_history = {station.TIME_METHODS[0]: data.iloc[:17]}
    graph = dict(nodes=[dict(algorithm='bias.prior_series_monthly_ratio')])
    option = dict(time_matching=station.TIME_METHODS[0], graph=graph)
    fitted = station.fit_graph_history(trial, trial.training, dict(recommended_graphs=[option]), option,
                                       trial.development, station_training_minimum)
    assert set(fitted.grid_time.dt.month) == set(range(1, 13))
    assert len(fitted) == 12
