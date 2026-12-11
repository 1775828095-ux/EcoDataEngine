import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.paired_station_search import prepare, station_baseline
from ecodata.algorithms.station_partition import station_partition_plan, station_training_minimum
from ecodata.evaluation.blocked_confirmation import time_blocks


def paired(clock):
    values = np.arange(len(clock), dtype=float)
    return pd.DataFrame(dict(station='S', grid_time=clock, background=values,
                             observed=values + .5, latitude=45., longitude=-89., unit='K'))


def test_located_training_observations_keep_original_clock_and_quality():
    from ecodata.algorithms.paired_station_search import paired_training_observation_table
    from ecodata.algorithms.platform_search import SearchInput, parse_inputs
    from ecodata.io.structures import table_frame

    clock = pd.date_range('2022-01-01',periods=16,freq='h')
    train = paired(clock[:14]).assign(time=clock[:14]-pd.Timedelta(minutes=2),qc_flag='Valid')
    train.loc[0,'qc_flag']='REJECTED'
    data = paired_training_observation_table(train,clock[14],'air_temperature','K')
    parsed, _ = parse_inputs([SearchInput('retained_station_training.nc','observations',
                                         bytes(data.to_netcdf(engine='h5netcdf')))])
    assert parsed[0][0]=='observations'
    obs = table_frame(parsed[0][1])
    assert obs.station_id.eq('S').all() and obs.unit.eq('K').all()
    assert obs.qc_flag.eq('VALID').all() and obs.qc_flag_source.eq('Valid').all()
    assert obs.split.eq('train').all() and obs.longitude.eq(-89.).all() and obs.latitude.eq(45.).all()
    pd.testing.assert_index_equal(pd.DatetimeIndex(obs.time).as_unit('ns'),
                                  pd.DatetimeIndex(train.time.iloc[1:]).as_unit('ns'))
    np.testing.assert_array_equal(obs.value,train.observed.iloc[1:])
    with pytest.raises(ValueError,match='严格早于'):
        paired_training_observation_table(train,clock[13],'air_temperature','K')
    with pytest.raises(ValueError,match='单位'):
        paired_training_observation_table(train,clock[14],'air_temperature','degC')
    assert station_training_minimum({'recommended_recipes':[{'steps':['bias.dynamic_regime']}]})==12


def test_dynamic_station_graph_receives_training_observations_only(monkeypatch):
    from ecodata.algorithms import registered_graph
    from ecodata.algorithms.paired_station_search import predict_partition
    from ecodata.desktop.station_recommendation import Trial

    clock = pd.date_range('2022-01-01',periods=26,freq='h')
    frame = paired(clock).assign(time=clock, qc_flag='VALID')
    train = frame.iloc[:14]
    application = frame.iloc[14:].drop(columns='observed')
    captured = []
    execute = registered_graph.execute_field_graph

    def check(graph,registry,context,**kwargs):
        obs = context.observations
        assert obs.split.eq('train').all()
        assert obs.station_id.eq('S').all()
        assert (obs.value == train.set_index('time').observed.reindex(obs.time).to_numpy()).all()
        assert obs.time.max() < application.time.min()
        captured.append(len(obs))
        return execute(graph,registry,context,**kwargs)

    monkeypatch.setattr(registered_graph,'execute_field_graph',check)
    graph = dict(nodes=[dict(id='dynamic',algorithm='bias.dynamic_regime',parents=['source:0'],parameters={})],
                 output='dynamic')
    # One location collapses to a constant spatial background in this kernel.
    # Verify its real scientific guard is reached after binding saved observations.
    with pytest.raises(Exception,match='背景场恒定'):
        predict_partition(graph,train,application,'air_temperature','K')
    method = 'station.time.exact'
    development = frame.iloc[14:20]
    trial = Trial(train.iloc[:4],development,frame.iloc[20:],{},fitting_history={method:train})
    _, issue = trial.score(dict(graph=graph,correction='generated_graph',time_matching=method),
                           development,dict(variable='air_temperature',unit='K'))
    assert '需要多个真实位置' in issue
    assert captured==[14]


def test_six_times_per_stage_before_mutation_with_same_baseline_and_final_reference():
    clock = pd.date_range('2000', periods=16, freq='h')
    frame = paired(clock)
    plan = station_partition_plan(clock, minimum_training=4)
    assert plan['ready'] and (plan['train_end'], plan['selection_end']) == (4,10)
    request = dict(unit='K', station_partitions={'S':plan})
    result = station_baseline(frame, request)
    assert result['baseline_selection']['denominator'] == 6
    _, _, select, confirm, protocol = prepare(frame,'temperature','K')
    for reference in [select, confirm]:
        assert [block['unique_times'] for block in time_blocks(reference)['blocks']] == [2,2,2]
    assert protocol['partition_support']['times_sha256'] == plan['times_sha256']
    changed = frame.copy()
    changed.loc[0,'grid_time'] -= pd.Timedelta(seconds=1)
    assert station_baseline(changed, request)['baseline_score_status'] == 'UNSCORABLE'
    assert station_partition_plan(clock[:15], minimum_training=4)['ready'] is False


def test_preserve_viable_existing_window_and_protect_previously_seen_times():
    clock = pd.date_range('2000', periods=32, freq='D')
    default = station_partition_plan(clock)
    assert (default['train_end'], default['selection_end']) == (16,24)
    plan = station_partition_plan(clock, training_through=clock[19])
    assert (plan['train_end'],plan['selection_end']) == (20,26) and plan['ready']
    assert not station_partition_plan(clock, training_through=clock[20])['ready']


@pytest.mark.parametrize(('size', 'shortage'), [(13,2), (14,1)])
def test_short_station_reports_only_unavoidable_missing_slots(size,shortage):
    clock = pd.date_range('2000', periods=size, freq='h')
    plan = station_partition_plan(clock)
    assert plan['training_count'] == 3 and not plan['ready']
    assert sum(plan['selection_shortfalls'] + plan['confirmation_shortfalls']) == shortage


def test_frozen_training_already_sufficient_for_later_recommendation():
    clock = pd.date_range('2000', periods=40, freq='D')
    plan = station_partition_plan(clock)
    request = dict(unit='K', minimum_training=20, station_partitions={'S':plan})
    result = station_baseline(paired(clock),request)
    assert result['baseline_score_status'] == 'SCORED'
    assert result['partition_support']['algorithm_minimum_training'] == 20
    request['minimum_training'] = 21
    assert station_baseline(paired(clock),request)['baseline_score_status'] == 'UNSCORABLE'


def test_supplement_training_while_preserving_the_frozen_evaluation_labels():
    clock = pd.date_range('2010',periods=18,freq='D')
    original = station_partition_plan(clock[2:])
    original_cuts = (original['train_end'], original['selection_end'])
    fixed = [i+2 for i in original_cuts]
    for minimum, missing in [(6,0),(8,2)]:
        plan = station_partition_plan(clock, minimum_training=minimum, fixed_cuts=fixed)
        assert plan['fixed_cuts'] == fixed and plan['training_shortfall'] == missing
        assert plan['selection_counts'] == original['selection_counts']
        assert plan['confirmation_counts'] == original['confirmation_counts']
        request = dict(unit='K', minimum_training=minimum, station_partitions={'S':plan})
        result = station_baseline(paired(clock),request)
        assert (result['baseline_score_status']=='SCORED') == (missing==0)
    with pytest.raises(ValueError,match='exposed'):
        station_partition_plan(clock, fixed_cuts=fixed, training_through=clock[fixed[0]])


def test_irregular_partition_exhaustive_support_and_block_edges():
    rng = np.random.default_rng(86)
    for n in range(7,42):
        offsets = np.cumsum(rng.choice([1,2,3,21,56], size=n))
        clock = pd.DatetimeIndex(pd.Timestamp('2024-01-01') + pd.to_timedelta(offsets, unit='min'))
        plan = station_partition_plan(clock)
        def counts(start, end):
            elapsed = offsets[start:end] - offsets[start]
            labels = np.minimum(2, elapsed * 3 // max(1, elapsed[-1]))
            return np.bincount(labels, minlength=3).tolist()
        possible = any(min(counts(c,e) + counts(e,n)) >= 2 for e in range(9,n-5) for c in range(3,e-5))
        assert plan['ready'] == possible
        best_support = max(sum(min(2, x) for x in counts(c,e) + counts(e,n))
                           for e in range(4,n) for c in range(3,e))
        assert best_support == 12 - sum(plan['selection_shortfalls'] + plan['confirmation_shortfalls'])
        cut, end = plan['train_end'], plan['selection_end']
        for lo, hi, phase in ((cut,end,'selection'),(end,n,'confirmation')):
            ref = xr.DataArray(np.ones(hi-lo),dims='time',coords={'time':clock[lo:hi]})
            blocks = time_blocks(ref)['blocks']
            assert plan[phase+'_counts'] == counts(lo,hi) == [b['unique_times'] for b in blocks]
            assert plan[phase+'_shortfalls'] == [max(0,2-b['unique_times']) for b in blocks]


def test_explicit_algorithm_contract_and_incomplete_station():
    request={'recommended_graphs':[{'graph':{'nodes':[{'algorithm':'bias.xsdba_eqm','parameters':{'nquantiles':18}}]}}]}
    assert station_training_minimum(request) == 36
    plan=station_partition_plan(pd.date_range('2000',periods=16, freq='h'), minimum_training=36)
    assert not plan['ready'] and plan['training_shortfall'] == 20
    assert '拟合期缺 20' in plan['reason']
    short = station_baseline(paired(pd.date_range('2000',periods=6,freq='h')), {'unit':'K'})
    assert short['baseline_score_status']=='UNSCORABLE'
    assert sum(short['partition_support']['selection_shortfalls'] + short['partition_support']['confirmation_shortfalls'])==9
    with pytest.raises(ValueError,match='distinct'):
        station_partition_plan(pd.to_datetime(['2000','2000']))
