"""Full verified live UTC MetPy or native metre kriging has no pixels to repair."""
from dataclasses import replace
from io import BytesIO
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_raster_pchip_scoped_interval import hour,ctx,VAR

PAIRS=[('station.metpy_linear','reconstruction.grid_gap_nearest',False),
       ('station.pykrige_universal3d','reconstruction.grid_gap_cubic',True)]

def make(height):
    d=hour(1).isel(time=0).drop_vars('time_bounds')
    d.time.attrs.pop('bounds')
    d[VAR].attrs.update(temporal_semantics='instantaneous',physical_definition='Measured instantaneous air temperature')
    d.attrs.update(source_id='independent approved geometry',source_role='model_estimate')
    y,x=d.lat.values,d.lon.values
    rng=np.random.default_rng(51)
    elat=np.r_[y[0]-.03,y[0]-.03,y[-1]+.04,y[-1]+.04,rng.uniform(y[0],y[-1],13)]
    elon=np.r_[x[0]-.05,x[-1]+.04,x[0]-.05,x[-1]+.04,rng.uniform(x[0],x[-1],13)]
    z=200+rng.random(17)*170.
    observations=pd.DataFrame(dict(latitude=elat,longitude=elon,
        value=278.+.008*z+.28*(elat-y.mean())+.36*(elon-x.mean())+.14*np.sin(np.arange(17)),
        variable='air_temperature',unit='K',time=pd.Timestamp(d.time.values).tz_localize('UTC'),
        station_id=['independent fit site %d'%i for i in range(17)],split='train',qc_flag='VALID'))
    observations.attrs.update(source_id='same instant independent measured temperature network',source_role='measured',
                              time_basis='UTC',crs='EPSG:4326',temporal_semantics='instantaneous')
    parameters=dict(observation_crs='EPSG:4326',observation_time_basis='UTC')
    if height:
        datum='WGS84 ellipsoidal geodetic height, native survey frame'
        observations['z']=z; observations['elevation_unit']='m'
        observations.attrs.update(vertical_unit='m',vertical_datum=datum)
        d.attrs['vertical_datum']=datum
        parameters.update(vertical_unit='m',target_z=[231.,341.])
    return replace(ctx(d),observations=observations,parameters=parameters)

def node(i,a,f,**p): return dict(id=i,algorithm=a,parents=[f],parameters=p)

def runner(c,*steps):
    return UnifiedAlgorithmPipeline(platform_registry()).run_graph(
        c,dict(nodes=list(steps),output=steps[-1]['id']),auto_bridge=False,allow_method_replanning=False)

@pytest.mark.parametrize('A,B,height',PAIRS)
def test_only_verified_live_complete_snapshot_is_a_no_op(A,B,height):
    c=make(height)
    a,b=node('a',A,'source:0'),node('b',B,'a',grid_gap_recovery=True)
    out=runner(c,a).data.dataset
    assert (out[VAR].dims==('z','lat','lon')) is height
    assert out.time.ndim==0 and np.isfinite(out[VAR]).all() and 'time_bounds' not in out
    with pytest.raises(DAGError) as actual:runner(c,a,b)
    info=actual.value.details['no_operation']
    assert actual.value.details['kind']=='no_new_information'
    assert info['executed'] is False and info['cells_to_reconstruct']==0
    assert info['kept_values']==out[VAR].size and info['parent_operation']==A
    assert actual.value.trace[-1]['status']=='SKIPPED_NO_NEW_INFORMATION'
    if height:
        assert info['retained_heights_m']==[231.,341.]
        assert info['vertical_datum']==out.z.attrs['vertical_datum']
    else:
        assert not info['actual_bounds_preserved'] and 'retained_heights_m' not in info
    file,_=artifact(out,'original-verified-UTC-result.nc',VAR)
    with xr.open_dataset(BytesIO(file[1])) as ds:
        xr.testing.assert_equal(ds[VAR],out[VAR])
        imported=replace(c,sources=(EcoDataBundle(ds.load()),))
    with pytest.raises(DAGError) as detached:runner(imported,dict(b,parents=['source:0']))
    assert detached.value.details['kind']!='no_new_information'
    wrong=replace(c,observations=c.observations.assign(time=c.observations.time+pd.Timedelta(minutes=4)))
    with pytest.raises(DAGError,match='epoch differ'):runner(wrong,a,b)

def test_unknown_height_reference_and_real_metpy_holes_do_not_skip():
    c=make(True)
    d=c.sources[0].dataset.copy(deep=True);d.attrs.pop('vertical_datum')
    ob=c.observations.copy(deep=True);ob.attrs.pop('vertical_datum')
    c=replace(c,sources=(EcoDataBundle(d),),observations=ob)
    a=node('a',PAIRS[1][0],'source:0');b=node('b',PAIRS[1][1],'a',grid_gap_recovery=True)
    assert 'vertical_datum' not in runner(c,a).data.dataset.z.attrs
    with pytest.raises(DAGError) as not_verified:runner(c,a,b)
    assert not_verified.value.details.get('kind')!='no_new_information'
    c=make(False)
    d=c.sources[0].dataset
    cc=replace(c,target_lat=(float(d.lat.values[0]-.25),*c.target_lat))
    a=node('a',PAIRS[0][0],'source:0');b=node('b',PAIRS[0][1],'a',grid_gap_recovery=True)
    assert bool(runner(cc,a).data.dataset[VAR].isnull().any())
    with pytest.raises(DAGError) as actual_gaps:runner(cc,a,b)
    assert actual_gaps.value.details.get('kind')!='no_new_information'
