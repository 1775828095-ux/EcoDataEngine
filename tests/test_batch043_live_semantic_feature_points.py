"""Sample each real normalized feature at an independently supplied point without losing its meaning."""
from dataclasses import replace
from io import BytesIO
import json
import numpy as np
import pytest
import xarray as xr
from scipy.interpolate import RegularGridInterpolator
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_cross_scale_stack import _dataset

def fixture():
    fine=np.linspace(.0625,.9375,8)
    middle=np.linspace(.125,.875,4)
    coarse=np.linspace(0.,1.,2)
    a=_dataset('cover',np.tile([1,1,2,2,1,1,2,2],(8,1)),fine,fine,kind='categorical')
    lai=_dataset('LAI',1+middle[:,None]+middle[None,:],middle,middle,units='m2 m-2').dataset
    temp=_dataset('temperature',280+4*coarse[:,None]+2*coarse[None,:],coarse,coarse,units='K').dataset
    pts=xr.Dataset(coords=dict(point=np.arange(5),lat=('point',[.19,.35,.49,.58,.71]),
            lon=('point',[.42,.41,.57,.76,.51])),attrs=dict(crs='EPSG:4326',
             source_role='surveyed_geometry',source_id='independent-real-point-coordinate-survey'))
    c=AlgorithmContext((a,EcoDataBundle(pts)),'feature_stack','multidimensional_array',tuple(middle),tuple(middle),
                       auxiliaries=(lai,temp))
    return c,pts

def node(i,a,*parents,**p):return dict(id=i,algorithm=a,parents=list(parents),parameters=p)

def run(c,*nodes):
    return UnifiedAlgorithmPipeline(platform_registry()).run_graph(c,dict(nodes=list(nodes),output=nodes[-1]['id']),
        auto_bridge=False,allow_method_replanning=False)

def test_078_actual_same_run_feature_vector_labels_units_and_native_point_values():
    c,pts=fixture()
    a=node('a','scale.semantic_stack','source:0')
    b=node('b','bridge.grid_to_points','a','source:1',method='linear')
    mid=run(c,a).data.dataset
    result=run(c,a,b)
    out=result.data.dataset
    query=np.column_stack([pts.lat.values,pts.lon.values])
    expected=np.stack([RegularGridInterpolator((mid.lat,mid.lon),v)(query) for v in mid.feature_stack.values])
    np.testing.assert_allclose(out.feature_stack,expected,rtol=0,atol=5.e-8)
    assert out.feature.values.tolist()==['cover__fraction_1','cover__fraction_2','LAI','temperature']
    normal=json.loads(out.attrs['normalization'])
    assert normal==json.loads(mid.attrs['normalization']) and normal['LAI']['source_units']=='m2 m-2'
    assert normal['temperature']['source_units']=='K'
    assert out.feature_stack.attrs['units']=='1' and out.feature_stack.attrs['spatial_semantics']=='feature_sample_estimate'
    assert out.attrs['source_role']=='model_estimate' and 'category_value' not in out.feature_stack.attrs
    altered=c.auxiliaries[0].copy(deep=True);altered.LAI.values[1,2]+=.77
    moved=run(replace(c,auxiliaries=(altered,c.auxiliaries[1])),a,b).data.dataset
    other=['cover__fraction_1','cover__fraction_2','temperature']
    np.testing.assert_array_equal(moved.feature_stack.sel(feature=other),out.feature_stack.sel(feature=other))
    assert float(abs(moved.feature_stack.sel(feature='LAI')-out.feature_stack.sel(feature='LAI')).max())>.1
    f,_=artifact(out,'actual-labelled-unitless-feature-samples.nc','feature_stack')
    with xr.open_dataset(BytesIO(f[1])) as read:
        xr.testing.assert_equal(read.feature_stack,out.feature_stack)
        assert json.loads(read.attrs['normalization'])==normal
    outside=pts.copy(deep=True);outside.lat.values[1]=1.25
    with pytest.raises(DAGError,match='inside the actual regional grid'):
        run(replace(c,sources=(c.sources[0],EcoDataBundle(outside))),a,b)
    cached=replace(c,sources=(EcoDataBundle(mid),c.sources[1]))
    with pytest.raises(DAGError,match='verified live semantic feature stack'):
        run(cached,dict(b,parents=['source:0','source:1']))

