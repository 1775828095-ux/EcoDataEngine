import numpy as np
import pandas as pd
import xarray as xr
from pyproj import Transformer

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.registered_graph import execute_field_graph
from ecodata.core.schemas import EcoDataBundle


def test_accumulation_bridge_preserves_every_hour_in_daily_total():
    times=pd.date_range('2000-01-01',periods=4)
    sources=[]
    for ticks,value,step in [(times,2.,np.timedelta64(1,'D')),
                             (pd.date_range(times[0],periods=96,freq='h'),.125,np.timedelta64(1,'h'))]:
        attrs=dict(units='mm',physical_variable='precipitation_amount',spatial_semantics='grid_estimate',
                   temporal_semantics='accumulation',data_kind='continuous')
        ds=xr.Dataset(dict(p=(('time','lat','lon'),np.full((len(ticks),2,2),value),attrs)),
                      coords=dict(time=ticks,lat=[30.,31.],lon=[110.,111.]),attrs=dict(crs='EPSG:4326',time_basis='UTC'))
        ds['time_bounds']=(('time','bounds'),np.c_[ticks.values,ticks.values+step]);ds.time.attrs['bounds']='time_bounds'
        sources.append(EcoDataBundle(ds))
    context=AlgorithmContext(tuple(sources),'p','continuous',parameters=dict(target_time_frequency='D'),
                             model_constraints=dict(unit='mm',nonnegative=True))
    graph=dict(nodes=[dict(id='f',algorithm='fusion.primary_weighted_mean',parents=['source:0','source:1'],
                          parameters=dict(primary_index=0,primary_share=.75))],output='f')
    out,_=execute_field_graph(graph,platform_registry(),context,auto_bridge=True)
    np.testing.assert_allclose(out.p,np.full((4,2,2),.75*2+.25*24*.125))


def test_projected_xy_bridge_preserves_time_without_cartesian_broadcast():
    times=pd.date_range('2000-01-01',periods=3);lat=np.linspace(30,31,4);lon=np.linspace(110,111,4)
    attrs=dict(units='mm',physical_variable='precipitation_amount',spatial_semantics='grid_estimate',temporal_semantics='instantaneous')
    values=np.full((3,4,4),2.);values[:,1,1]=np.nan
    a=xr.Dataset(dict(p=(('time','lat','lon'),values,attrs)),coords=dict(time=times,lat=lat,lon=lon),attrs=dict(crs='EPSG:4326'))
    transform=Transformer.from_crs('EPSG:4326','EPSG:3857',always_xy=True)
    x,_=transform.transform(lon,np.full(4,30.));_,y=transform.transform(np.full(4,110.),lat)
    b=xr.Dataset(dict(p=(('time','y','x'),np.full((3,4,4),3.),attrs)),
                 coords=dict(time=times,x=x,y=np.linspace(y.min(),y.max(),4)),attrs=dict(crs='EPSG:3857'))
    context=AlgorithmContext((EcoDataBundle(a),EcoDataBundle(b)),'p','continuous',
                             target_lat=lat,target_lon=lon,model_constraints=dict(unit='mm',nonnegative=True))
    graph=dict(nodes=[dict(id='f',algorithm='fusion.series_missing_fallback',parents=['source:0','source:1'],
                          parameters=dict(primary_index=0))],output='f')
    out,_=execute_field_graph(graph,platform_registry(),context,auto_bridge=True)
    assert out.p.dims==('time','lat','lon')
    np.testing.assert_allclose(out.p,np.where(np.isfinite(values),values,3.))
