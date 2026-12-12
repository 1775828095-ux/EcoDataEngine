from contextlib import ExitStack
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.desktop import sampled_grid as sg
from ecodata.desktop.windowed_grid_recipe import source, Resampling
from ecodata.algorithms.streaming_deployment import stream_frozen_graph


def inputs(folder, change=0, alternating=False):
    rows = []
    dates = pd.date_range('2022-01-01',periods=40)
    for i in range(2):
        vals = np.full((40,32,32),3+i,dtype='float32')
        if alternating:
            wave = np.repeat([1.,-1.]*8,2)
            vals[:] = 10 + (4 if i else 1)*wave
        vals[36:] += change
        path = folder/f'{i}.nc'
        attrs = dict(units='mm',physical_variable='precipitation_amount',physical_definition='test',
                     spatial_semantics='grid_estimate',temporal_semantics='instantaneous')
        ds = xr.Dataset(dict(p=(('time','lat','lon'),vals,attrs)),
            coords=dict(time=dates,lat=np.arange(32),lon=np.arange(32)),attrs=dict(crs='EPSG:4326',source_id=f'source{i}'))
        ds.to_netcdf(path,engine='netcdf4')
        rows.append(dict(ref=(path,None,None,None),bytes=path.stat().st_size,format='NetCDF'))
    return rows,dates


def test_weighted_chunk_invariance(tmp_path):
    rows,_ = inputs(tmp_path)
    for size in (1,7):
        out = tmp_path/f'weighted-{size}.nc'
        stream_frozen_graph([r['ref'][0] for r in rows],'p',sg._graph(0,True,.75),out,
                            model_constraints=dict(nonnegative=True),block_frames=size)
        with xr.open_dataset(out) as ds:
            np.testing.assert_allclose(ds.p,3.25)


def test_frozen_tree_and_missing_support(tmp_path):
    rows,_ = inputs(tmp_path)
    import netCDF4
    with netCDF4.Dataset(rows[0]['ref'][0],'r+') as ds:
        ds['p'][2:6] = 5
        ds['p'][7] = np.nan
    tree = dict(node_id='root',condition=dict(feature='source_0',op='>',threshold=4),
                left=dict(node_id='l',candidate_id='b'),right=dict(node_id='r',candidate_id='a'))
    graph = dict(sg._graph(0,True),regime=tree,branches=dict(a=sg._graph(0,True),b=sg._graph(1,True)))
    out = tmp_path/'tree.nc'
    stream_frozen_graph([r['ref'][0] for r in rows],'p',graph,out,block_frames=3,
                        model_constraints=dict(nonnegative=True))
    with xr.open_dataset(out) as ds:
        expected = np.full((40,32,32),3.)
        expected[2:6] = expected[7] = 4.
        np.testing.assert_array_equal(ds.p,expected)


@pytest.mark.parametrize('alternating',[False,True])
def test_seal_and_delivery(tmp_path,monkeypatch,alternating):
    monkeypatch.setattr(sg.psutil,'virtual_memory',lambda: type('M',(),dict(available=16*2**20)))
    frozen = []
    for change in (0,10):
        folder = tmp_path/str(change)
        folder.mkdir()
        rows, dates = inputs(folder,change,alternating)
        pairs = [(i,i) for i in range(len(dates))]
        seal = list(map(str,dates[36:]))
        task = dict(fields=[(0,'p'),(1,'p')],quantity='precipitation_amount',unit='mm',
            locked_holdout=dict(window=[0,0,32,32],times=pairs[32:]),recipe_review_units=dict(times=pairs[32:36]),
            mutation_confirmation_times=seal,mutation_reservation=dict(status='RESERVED',
            frozen_before_recommendation_review=True,confirmation_times=seal,recommendation_review_times=list(map(str,dates[32:36]))))
        with ExitStack() as stack:
            a,b = [source(stack,r,dict(name='p'),'mm') for r in rows]
            a.source_index,b.source_index = 0,1
            result = sg.try_stream(stack,dict(rows=rows),'test',task,folder,None,a,b,a.whole,pairs,Resampling.bilinear,None)
            report = result['original_report'][0]
            frozen.append(json.loads(dict(result['files'])['selection_freeze.json']))
            with xr.open_dataset(result['grid_product']) as out:
                if alternating:
                    assert report['status']=='PROXY_CONFIRMED',report
                    graph = frozen[-1]['graphs'][report['deployed']]
                    params = graph['records']['f']['parameters']
                    share = params['primary_share']
                    weight = share if params['primary_index']==0 else 1-share
                    expected = 10+change+(4-3*weight)*np.repeat([1.,-1.]*8,2)
                    np.testing.assert_allclose(out.p[36:],np.broadcast_to(expected,(4,32,32)),rtol=1e-6)
                else:
                    assert report['status']=='BASELINE_RETAINED'
                    np.testing.assert_array_equal(out.p[36:],3+change)
            task['mutation_confirmation_times'] = []
            with pytest.raises(ValueError):
                sg._partition(task,a,b,a.whole,pairs)
    assert frozen[0] == frozen[1]
