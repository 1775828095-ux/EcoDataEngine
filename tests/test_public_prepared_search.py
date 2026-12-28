"""Synthetic functional checks of real preprocessing before the shared search."""
import json
import numpy as np
import xarray as xr
import pytest
from ecodata.algorithms.platform_search import SearchInput, parse_inputs
from ecodata.algorithms.static_raster_search import submit

def field(n, unit, value):
    return xr.Dataset({'temperature':(('lat','lon'),np.full((n,n),value),
        dict(units=unit,data_kind='continuous',physical_variable='air_temperature',physical_definition='air temperature',
             temporal_semantics='instantaneous',spatial_semantics='grid_estimate'))},
        coords={'lat':30+(np.arange(n)+.5)/n,'lon':110+(np.arange(n)+.5)/n},
        attrs={'crs':'EPSG:4326'})

@pytest.mark.parametrize('explicit_reference',[False,True])
def test_prepared_fields_reach_search_without_reusing_raw_bytes(tmp_path,monkeypatch,explicit_reference):
    a=field(6,'K',283.15); b=field(4,'degC',10.)
    inputs=[SearchInput('a.nc','primary',a.to_netcdf(engine='h5netcdf')),
            SearchInput('b.nc','background',b.to_netcdf(engine='h5netcdf'))]
    raw=[i.content for i in inputs]; captured={}
    def delegated(items,request,evaluation,folder,**kwargs):
        parsed,_=parse_inputs(items)
        vals=[ds.temperature for _,ds in parsed]
        assert all(v.attrs['units']=='K' for v in vals)
        xr.testing.assert_equal(vals[0].lat,vals[1].lat)
        xr.testing.assert_equal(vals[0].lon,vals[1].lon)
        for v in vals: np.testing.assert_allclose(v.values,283.15,atol=1e-6)
        captured['shape']=vals[0].shape
        # This test checks delegation, not optimizer quality or success.
        return dict(status='NO_CANDIDATES',best=None)
    monkeypatch.setattr('ecodata.algorithms.field_mutation.submit',delegated)
    reference_field=a.temperature.copy(deep=True)
    reference_field.attrs['split']='search_validation'
    reference=type('Reference',(),{'reference':reference_field.to_dataset()})() if explicit_reference else None
    submit(inputs,dict(task='multisource',variable='temperature',unit='K',semantic_type='continuous'),
        None,tmp_path,budget={},seed=11,validation=reference)
    assert captured['shape']==((6,6) if explicit_reference else (3,3))
    assert [i.content for i in inputs]==raw
    report=json.loads((tmp_path/'input_preparation.json').read_text(encoding='utf8'))
    assert report['grid_alignment'][0]['source_index']==1
    assert report['grid_alignment'][0]['algorithm']=='bridge.reproject_crs'

def test_paired_temporal_nodes_need_real_clock_and_explicit_frequency():
    from ecodata.algorithms.platform_search import platform_registry
    from ecodata.algorithms.spatial_registry_binding import _paired_field_context
    import pandas as pd
    plugin=platform_registry().get('temporal.semantic')
    values=np.ones((4,2))
    cohort={'allxy':np.array([[110.,30.],[111.,31.]])}
    request={'variable':'temperature','unit':'K','temporal_semantics':'instantaneous','target_time_frequency':'2D'}
    with pytest.raises(ValueError,match='actual timestamps'):
        _paired_field_context(plugin,[values],cohort,request)
    cohort['times']=pd.date_range('2024-05-01',periods=4,freq='D')
    context=_paired_field_context(plugin,[values],cohort,request)
    np.testing.assert_array_equal(context.sources[0].dataset.time,cohort['times'].values)
    with pytest.raises(ValueError,match='declared target frequency'):
        _paired_field_context(plugin,[values],cohort,{k:v for k,v in request.items() if k!='target_time_frequency'})

