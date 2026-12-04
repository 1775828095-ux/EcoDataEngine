"""Synthetic control cases for sampled two-grid DAGs, not environmental accuracy."""
import numpy as np
import pytest
import xarray as xr

from ecodata.desktop import recipe_trials,recommendations,windowed_grid_recipe as windows

ALIGN='raster_task.spatial.bilinear'
PROTOCOL=dict(version='registered_graph_v1',source_count=2,alignments=[ALIGN],variable='air_temperature')


def option(parents,share=.8):
    return dict(task='C1:fusion',recipe='generated_graph',alignment=ALIGN,
                graph=dict(nodes=[dict(id='filter',algorithm='spatial.median_filter',
                                       parents=[parents[0]],parameters={}),
                                  dict(id='combine',algorithm='fusion.primary_weighted_mean',
                                       parents=['filter',parents[1]],parameters=dict(primary_index=0,primary_share=share))],
                           output='combine'))


def test_graph_contract_preserves_alternative_edges_and_scopes_rejections():
    plan=dict(tasks=[dict(id='C1:fusion',operation='fusion',context={},allowed_recipes=[],graph_protocol=PROTOCOL)])
    a=option(['source:0','source:1'])
    b=option(['source:1','source:0'])
    missing=option(['source:8','source:1'])
    rows=recommendations.validate(dict(recommendations=[missing,a,b,a,dict(a,alignment='unknown')]),plan)
    assert len(rows)==2 and len({row['id'] for row in rows})==2
    assert [row['graph'] for row in rows]==[a['graph'],b['graph']]
    assert all(len(row['rejected_graph_reasons'])==2 for row in rows)
    tried={recipe_trials.revision_key(rows[0])}
    replies=iter([a,b])
    choice=recipe_trials.request_revision(lambda request:next(replies),'C1:fusion',rows[0],{},[],[],{},
                                          protocol=PROTOCOL,tried=tried)
    assert choice['graph']==b['graph'] and choice['alignment']==ALIGN
    stop=iter([{'recipe':None}])
    assert recipe_trials.request_revision(lambda request:next(stop),'C1:fusion',rows[0],{},[],[],{},
                                          protocol=PROTOCOL,tried=tried) is None
    with pytest.raises(ValueError,match='topological'):
        recommendations.validate(dict(recommendations=[missing]),plan)


def test_distinct_graphs_run_on_same_window_and_reach_shared_search(tmp_path):
    from test_desktop_joint_recipe_sampling import row,task_for
    from ecodata.algorithms.platform_search import platform_registry
    from contextlib import ExitStack
    from scipy.ndimage import median_filter

    source=np.arange(128.,dtype=float).reshape(16,8)
    source[4,4]+=80
    fields=[];rows=[]
    for i,values in enumerate((source,source+3)):
        attrs=dict(units='degC',physical_definition='synthetic same temperature',spatial_semantics='point')
        path=tmp_path/f'grid-{i}.nc'
        xr.Dataset({'temperature':(('lat','lon'),values,attrs)},coords=dict(lat=30+np.arange(16.)*.1,
                   lon=110+np.arange(8.)*.1),attrs={'crs':'EPSG:4326'}).to_netcdf(path,engine='h5netcdf')
        fields.append(dict(name='temperature',unit='degC',**attrs));rows.append(row(path,'NetCDF',fields[-1]))
    task,_=task_for('windowed_grid_recipe',fields,ALIGN)
    scan=dict(rows=rows)
    graphs=[recommendations.validate_graph_option(option(p),PROTOCOL) for p in
            (['source:0','source:1'],['source:1','source:0'])]
    with ExitStack() as stack:
        a,b,window,times=windows.pair(stack,scan,task)
        left,right,affine=windows.read_pair(a,b,window,times[0],windows.ALIGN[ALIGN])
        out,trace=windows.window_algorithm_graph(platform_registry(),graphs[0]['graph'],task,a,affine,None,left,right)
        expected=.8*median_filter(left,size=3,mode='nearest')+.2*right
        np.testing.assert_allclose(out[2:-2,2:-2],expected[2:-2,2:-2])
        assert trace
    reports=[windows.review(scan,dict(task,trial_graph=g['graph'],window_trial_seed=37),[ALIGN]) for g in graphs]
    assert all(r['graph_execution'] and r['sampled_scores'] for r in reports)
    assert [m['unit'] for m in reports[0]['sampled_scores']]==[m['unit'] for m in reports[1]['sampled_scores']]
    assert reports[0]['sampled_scores'][0]['candidate']['RMSE']!=reports[1]['sampled_scores'][0]['candidate']['RMSE']
    result=windows.run(scan,'C1:fusion',dict(task,recipes=[[],[]],recommended_graphs=graphs),tmp_path/'result','data_only',None)
    search=result['grid_searches']['C1:fusion']
    assert len(search['recommendation_validation'])==2
    assert all(receipt['status']=='PASS' for receipt in search['recommendation_validation'])
    assert search['delivery_status']=='BASELINE_RETAINED' and result['files']


@pytest.mark.parametrize("method",["raster_task.spatial.nearest",ALIGN,"spatial.regrid.conservative"])
def test_window_preparation_is_identical_for_opposite_latitude_storage(method):
    from affine import Affine
    from ecodata.spatial.regridding import reconstruction_grid_input
    from rasterio.crs import CRS
    a=Affine(.1,0,110.,0,-.1,35.)
    b=a@Affine.translation(0,9)@Affine.scale(1,-1)
    v=np.arange(9*12.,dtype=float).reshape(9,12)
    crs=CRS.from_epsg(4326)
    result=reconstruction_grid_input(v,a,crs,windows.ALIGN[method])
    flipped=reconstruction_grid_input(v[::-1],b,crs,windows.ALIGN[method])
    np.testing.assert_allclose(result,flipped[::-1])
