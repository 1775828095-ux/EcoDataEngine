import hashlib
import io
import zipfile

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from pyproj import CRS

from ecodata.algorithms.platform_search import make_context
from ecodata.models.component_service import prepare_components
from ecodata.models.engineering.ports import InputPort,canonical
from ecodata.models.engineering.preparation import _source_on_port


def upload(name,ds):
    stream=io.BytesIO(ds.to_netcdf(engine='scipy'))
    stream.name=name
    return stream


def grid():
    times=pd.date_range('2010-01-01',periods=2)
    ds=xr.Dataset({'temp':(('time','lat','lon'),np.arange(8.).reshape(2,2,2),
            dict(units='K',temporal_semantics='instantaneous',grid_mapping='mapping')),
        'unknown_field':(('lat','lon'),np.ones((2,2)),dict(units='K')),
        'mapping':((),0,dict(crs_wkt=CRS.from_epsg(4326).to_wkt()))},
        coords=dict(time=times,lat=[20.,21.],lon=[110.,111.]))
    ds.time.attrs['time_basis']='utc'
    return ds


def test_selected_field_retains_its_own_cf_support_in_search():
    ds=grid()
    request=dict(task='spatial',variable='temp',unit='K',semantic_type='continuous')
    context,_,_=make_context([('primary',ds)],request)
    bound=context.sources[0].dataset
    assert CRS.from_user_input(bound.attrs['crs'])==CRS.from_epsg(4326)
    assert bound.temp.attrs['grid_mapping'] in bound and 'unknown_field' not in bound
    assert 'crs' not in ds.attrs
    with pytest.raises(ValueError,match='UNKNOWN CRS'):
        make_context([('primary',ds)],dict(request,variable='unknown_field'))


def test_field_dependencies_follow_ancillary_chain_and_recovery_mask():
    from ecodata.models.scientific_schema import field_dependencies
    ds=grid()
    ds['sigma']=xr.ones_like(ds.temp).assign_attrs(ancillary_variables='qc')
    ds['qc']=xr.zeros_like(ds.temp,dtype='uint8')
    ds['estimated']=xr.zeros_like(ds.temp,dtype='uint8')
    ds.temp.attrs.update(ancillary_variables='sigma',recovery_mask='estimated')
    assert field_dependencies(ds,'temp')=={'temp','sigma','qc','estimated','mapping','time','lat','lon'}


def test_engineering_port_consumes_valid_field_mapping_and_axis_time():
    ds=grid()
    target=canonical(np.zeros((2,1)),ds.time.values,[110.],[20.],'temp','K','instantaneous')
    target.attrs['time_basis']='UTC'
    port=InputPort('source','t','temp','K','instantaneous','weather',target,{})
    source=dict(dataset=ds,field='temp',source_id='separate')
    result=_source_on_port(source,port)
    np.testing.assert_array_equal(result.temp[:,0],[0.,4.])
    ds.time.attrs['time_basis']='LST'
    with pytest.raises(ValueError,match='时间基准'):
        _source_on_port(source,port)


def test_legacy_preparation_keeps_good_field_and_writes_its_cf_binding(tmp_path,monkeypatch):
    from test_minimal_workbench import upload as weather_grid
    from ecodata.algorithms.automatic_preparation import prepare_uploads
    from ecodata.models import conversion_bridge
    from ecodata.models.preparation_bridge import source_report
    monkeypatch.setattr(conversion_bridge,'entry_points',lambda **kw:[])
    with xr.open_dataset(weather_grid()) as data:ds=data.load()
    ds.attrs.pop('crs')
    ds['mapping']=grid().mapping
    ds.air_temperature_max.attrs['grid_mapping']='mapping'
    ds['other']=ds.air_temperature_max.copy(deep=True)
    ds.other.attrs=dict(units='K',grid_mapping='absent')
    report=source_report([('input.nc',ds)],'air_temperature_max',{})
    assert CRS.from_user_input(report['sources'][0]['crs'])==CRS.from_epsg(4326)
    assert not source_report([('input.nc',ds)],'other',{})['sources'][0]['crs']
    result=prepare_uploads([upload('input.nc',ds)],'swat_plus',tmp_path)
    manifest=result['manifest']
    assert manifest['preparation']['tasks'][0]['result']['status']=='UNCHANGED_COMPLETE_INPUT'
    with zipfile.ZipFile(result['archive']) as z:
        with xr.open_dataset(io.BytesIO(z.read(manifest['products'][0]['path']))) as product:
            assert 'other' not in product and product.air_temperature_max.attrs['grid_mapping'] in product
            np.testing.assert_array_equal(product.air_temperature_max,ds.air_temperature_max)


def test_spatial_fusion_adapter_accepts_bound_field_crs_without_borrowing():
    from test_spatial_relationship_fusion import fixture
    from ecodata.algorithms.platform_search import parse_inputs
    from ecodata.algorithms.spatial_fusion_task import SpatialTask
    items,request,_=fixture()
    parsed,audit=parse_inputs(items)
    ds=next(ds for role,ds in parsed if role=='primary')
    ds.attrs.pop('crs')
    ds['mapping']=grid().mapping
    ds.temperature.attrs['grid_mapping']='mapping'
    ds['unknown_field']=('lon',np.ones(ds.sizes['lon']))
    task=SpatialTask.build(parsed,request,audit)
    assert 'unknown_field' not in task.fields[0] and 'crs' not in ds.attrs
    ds.attrs['crs']='EPSG:3857'
    with pytest.raises(ValueError,match=r'conflict.+temperature'):
        SpatialTask.build(parsed,request,audit)


def test_automatic_weather_writes_only_the_valid_source_with_field_level_crs(tmp_path):
    from test_minimum_task_inputs import rain
    ds=rain()
    ds.attrs.clear()
    ds.time.attrs['time_basis']='UTC'
    ds['mapping']=grid().mapping
    ds.precipitation.attrs['grid_mapping']='mapping'
    ds['unknown_field']=('time',[9.,8.,7.])
    bad=ds.copy(deep=True)
    bad.attrs['crs']='EPSG:3857'
    result=prepare_components([upload('a.nc',bad),upload('b.nc',ds)],'swat_plus',tmp_path)
    report=result['manifest']['preparation']['tasks'][0]['validation']
    assert report['source_time_basis']=='UTC'
    assert 'a.nc / precipitation' in report['auto_weather_skipped'][0] and 'crs' in report['auto_weather_skipped'][0]
    with zipfile.ZipFile(result['archive']) as z:
        assert '2010 1 1.0' in z.read('components/station.pcp').decode()


@pytest.mark.parametrize('target_conflict',[True,False])
def test_native_target_must_agree_with_its_own_mapping_and_product(tmp_path,target_conflict):
    native=grid()
    native.attrs['crs']='EPSG:3857' if target_conflict else 'EPSG:4326'
    target=upload('target.nc',native)
    digest=hashlib.sha256(target.getvalue()).hexdigest()
    product=native[['temp']].copy()
    product.temp.attrs.pop('grid_mapping')
    product.attrs=dict(crs='EPSG:3857',native_reference_sha256=digest)
    with pytest.raises(ValueError,match='原生目标'):
        prepare_components([target,upload('product.nc',product)],'camx',tmp_path,
            task=dict(type='model_component',operation='update_field',input='product.nc',
                      configuration=dict(target='target.nc',target_sha256=digest,variable='temp')))
    assert not (tmp_path/'EcoData-native-components.zip').exists()
