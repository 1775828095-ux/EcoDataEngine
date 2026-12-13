import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.streaming_deployment import stream_frozen_graph


def graph():
    return dict(key='p',records={
        's0':dict(operation='source',parents=[],parameters=dict(source='source0')),
        's1':dict(operation='source',parents=[],parameters=dict(source='source1')),
        'f':dict(operation='fusion.series_missing_fallback',parents=['s0','s1'],parameters=dict(primary_index=0)),
        'p':dict(operation='constraint.series_nonnegative',parents=['f'],parameters={})})


@pytest.mark.parametrize('block',[1,4,20])
def test_all_values_equal_whole_array_oracle_across_boundaries(tmp_path,block):
    a=np.arange(35,dtype='float32').reshape(7,5)-4
    a[::2,1]=np.nan
    b=np.ones_like(a)*3
    attrs=dict(units='mm',physical_variable='precipitation_amount',
        spatial_semantics='grid_estimate',temporal_semantics='instantaneous')
    paths=[]
    for i,v in enumerate([a,b]):
        ds=xr.Dataset(dict(p=(('time','point'),v,attrs)),coords=dict(time=np.arange(7),point=np.arange(5)))
        path=tmp_path/f'{i}.nc';ds.to_netcdf(path,engine='netcdf4');paths.append(path)
    result=stream_frozen_graph(paths,'p',graph(),tmp_path/'out.nc',block_frames=block,
                              model_constraints=dict(nonnegative=True))
    with xr.open_dataset(result['output']) as out:
        np.testing.assert_array_equal(out.p,np.maximum(0,np.where(np.isfinite(a),a,b)))
    assert result['values_read_back']==35 and result['finite_values']==35
    assert not result['reference_used'] and not result['selection_performed']


def test_unknown_temporal_operation_is_rejected_before_io(tmp_path):
    g=graph();g['records']['p']['operation']='temporal.raster_linear'
    with pytest.raises(ValueError,match='separability'):
        stream_frozen_graph([],'p',g,tmp_path/'out.nc')


def test_missing_fallback_rejects_cross_product_of_differently_named_grids():
    from ecodata.algorithms.series_fusion import SeriesMissingFallback
    from ecodata.algorithms.contracts import AlgorithmContext
    from ecodata.core.schemas import EcoDataBundle
    attrs=dict(units='mm',physical_variable='precipitation_amount',spatial_semantics='grid_estimate',temporal_semantics='instantaneous')
    a=xr.Dataset(dict(p=(('time','lat','lon'),np.ones((2,2,2)),attrs)),coords=dict(time=[0,1],lat=[30,31],lon=[110,111]))
    b=a.rename(dict(lat='y',lon='x'))
    ctx=AlgorithmContext((EcoDataBundle(a),EcoDataBundle(b)),'p','continuous',parameters=dict(primary_index=0))
    with pytest.raises(ValueError,match='named dimensions'):
        SeriesMissingFallback().run(ctx)
