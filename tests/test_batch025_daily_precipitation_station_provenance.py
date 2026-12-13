"""Hourly model recovery may contribute to a bounded daily donor, not fabricate a day."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from dataclasses import replace
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.station_series import station_target_from_dataset
from ecodata.core.schemas import EcoDataBundle


def test_hourly_ffill_then_true_store_daily_support_and_actual_provenance():
    ts=pd.date_range('2025-01-01',periods=96,freq='h')
    value=np.arange(96,dtype=float) / 10
    value[:24]=np.nan
    value[26]=np.nan
    ds=xr.Dataset({'rain':('time',value,dict(units='mm',data_kind='continuous',source_role='model_estimate',
      spatial_semantics='point',physical_variable='precipitation_amount',temporal_semantics='accumulation',time_basis='UTC')),
      'time_bounds':(('time','bounds'),np.column_stack((ts.values,(ts+pd.Timedelta(hours=1)).values)))},
      coords=dict(time=ts,lat=34.41,lon=-119.88),
      attrs=dict(crs='EPSG:4326',source_id='actual-model',station_id='actual-53152',time_basis='UTC',source_role='model_estimate'))
    ds.time.attrs.update(bounds='time_bounds',time_basis='UTC')
    site=xr.Dataset(coords=dict(lat=34.41,lon=-119.88),attrs=dict(crs='EPSG:4326',source_id='independent-site',
       station_id='actual-53152',source_role='measured'))
    chosen=station_target_from_dataset(site)
    c=AlgorithmContext((EcoDataBundle(ds),),'rain','continuous',parameters={'verified_station_target':chosen})
    p=UnifiedAlgorithmPipeline(platform_registry())
    A=dict(id='a',algorithm='baseline.temporal_ffill',parents=['source:0'],parameters={})
    T=dict(id='day',algorithm='temporal.semantic_resample',parents=['a'],parameters={'target_time_frequency':'1D'})
    S=dict(id='point',algorithm='bridge.station_series',parents=['day'],parameters={'series_kind':'daily_precipitation'})
    B=dict(id='b',algorithm='reconstruction.daily_nearest',parents=['point'],parameters={})
    def run(context,nodes):return p.run_graph(context,dict(nodes=nodes,output=nodes[-1]['id']),allow_method_replanning=False).data.dataset
    prepared=run(c,[A,T])
    np.testing.assert_array_equal(prepared.rain__recovered,[0,1,0,0])
    assert np.isnan(prepared.rain.values[0])
    assert prepared.lat.item()==34.41 and prepared.lon.item()==-119.88
    b=run(c,[A,T,S,B])
    expect=np.nansum(value[24:48])+value[25]
    assert b.rain.isel(time=0).item()==pytest.approx(expect)
    assert b.rain.attrs['units']=='mm/day' and b.attrs['source_role']=='model_estimate'
    np.testing.assert_array_equal(b.rain__recovered.values[:,0,0],[1,1,0,0])
    invalid=ds.isel(time=np.r_[np.arange(12),np.arange(13,len(ts))])
    with pytest.raises(ValueError,match='coverage|contiguous|completely cover|ordered'):
        run(replace(c,sources=(EcoDataBundle(invalid),)),[A,T,S,B])
