from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.desktop.station_shared_scope import shared_review_scope


def case(other, field):
    task = dict(id='S', candidate='S', operation='fusion', context={'fields':['D1.F1','D2.F1']})
    sibling = dict(id='G', candidate='G', operation='fusion', context={'fields':[field]})
    bound = {('S','fusion'):dict(route='station_grid', grid_index=0, grid_name='temp',
                                 table_index=1, table_name='temperature'), ('G','fusion'):other}
    scan = {'rows':[dict(fields=[{'name':'temp'}]), dict(fields=[{'name':'temperature'}])]}
    clock = pd.date_range('2024-01-01', periods=4, freq='24h')
    frame = pd.DataFrame(dict(station=['B','B','A','A'], time=clock-pd.Timedelta(minutes=7), grid_time=clock,
                              native_t=np.arange(4), native_y=1, native_x=2))
    return scan, task, {'exact':frame, 'nearest':frame}, bound, {field:[task, sibling]}


def test_interpolated_backup_reserves_both_native_times():
    args = case(dict(route='windowed_grid_recipe', window_graph_inputs=[9,0],
                     locked_holdout={'times':[(0,[1,2,.3])]}), 'D1.F1')
    keys, unknown = shared_review_scope(*args)
    assert keys == {(0,'temp'):{(1,1,2),(2,1,2)}} and not unknown


def test_full_scan_respects_native_window_axis_order_and_backup_halo(tmp_path):
    from ecodata.desktop.station_shared_scope import outside_other_reviews
    other = dict(route='windowed_grid_recipe', window_graph_inputs=[2,0], unit='K',
                 fields=[(2, 'primary'), (0, 'temp')], field_metadata=[{'name':'primary'}, {'name':'temp'}],
                 locked_holdout={'times':[(0, (1,2,.5))], 'window':[2,2,2,2]})
    scan, task, rows, gated, consumers = case(other, 'D1.F1')
    for index, name in other['fields']:
        path = tmp_path / f'{name}.nc'
        times = pd.date_range('2024-01-02 12:00' if index == 2 else '2024-01-01', periods=4, freq='D')
        longitude = np.arange(8) if index == 2 else np.arange(7,-1,-1)
        xr.Dataset({name:(('time','lat','lon'),np.ones((4,8,8)),dict(units='K',temporal_semantics='instantaneous'))},
            coords=dict(lon=longitude, lat=np.arange(8), time=times), attrs={'crs':'EPSG:4326'}).to_netcdf(path)
        meta = dict(name=path.name, fields=[{'name':name}],bytes=path.stat().st_size,
                    ref=(path,'',None,None),containers=[],format='NetCDF')
        if index == len(scan['rows']):
            scan['rows'].append(meta)
        else:
            scan['rows'][index] = meta
    _, unknown = shared_review_scope(scan, task, rows, gated, consumers)
    assert not unknown
    saved = gated['S', 'fusion']
    rule, = saved['station_other_review_scopes']
    assert rule['native_window'] == [3,3,7,7] and rule['values'] == [1,2]
    unseen = pd.DataFrame(dict(native_t=[1,2,1,2,3],native_y=[3,6,7,6,4],native_x=[3,6,6,7,4]))
    assert outside_other_reviews(unseen, saved).index.tolist() == [2,3,4]


@pytest.mark.parametrize(('category','groups','expected'), [
    ('station',['A'],[2,3]), ('day',['2024-01-01'],[1]), ('month',['2023-12'],[0])])
def test_table_scope_uses_raw_observation_clock_and_station(monkeypatch, category, groups, expected):
    from ecodata.desktop import indexed_table_recipe
    args = case(dict(route='indexed_table_recipe', fields=[(1,'temperature'),(8,'aux')],
                     locked_holdout={'groups':groups}), 'D2.F1')
    monkeypatch.setattr(indexed_table_recipe, 'pair', lambda *a:[SimpleNamespace(category=category), None])
    keys, unknown = shared_review_scope(*args)
    frame = args[2]['exact']
    assert keys[(1,'temperature')] == {(frame.station[i], frame.time[i].isoformat()) for i in expected}
    assert not unknown


def test_independent_utc_day_with_end_labels_is_mapped_to_native_positions(tmp_path):
    other = dict(route='independent_grid_search', fields=[(0,'temp'),(2,'backup')], cf_daily=True,
                 target_grid='fixed', locked_holdout={'days':['2024-01-01']})
    scan, task, rows, bound, consumers = case(other, 'D1.F1')
    clock = rows['exact'].grid_time.to_numpy()
    for index,name in other['fields']:
        path = tmp_path / f'{name}.nc'
        xr.Dataset({'time_bounds':(('time','edge'),np.column_stack([clock - np.timedelta64(1,'D'),clock]))},
                   coords={'time':clock}).to_netcdf(path)
        row = dict(fields=[{'name':name}], name=path.name, bytes=path.stat().st_size, ref=(path,'',None,None), containers=[])
        if index == len(scan['rows']):
            scan['rows'].append(row)
        else:
            scan['rows'][index] = row
    keys, unknown = shared_review_scope(scan, task, rows, bound, consumers)
    assert not unknown
    assert keys == {(0,'temp'):{(1,1,2)}}


def test_unknown_scope_only_affects_shared_field():
    args = case(dict(route='unmapped',locked_holdout={'opaque':True}), 'D2.F1')
    keys, unknown = shared_review_scope(*args)
    assert not keys and list(unknown) == [(1,'temperature')]
    assert 'unmapped' in unknown[(1,'temperature')]
    assert shared_review_scope(*args[:-1], {}) == ({}, {})
