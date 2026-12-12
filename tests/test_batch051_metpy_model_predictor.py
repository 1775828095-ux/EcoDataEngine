"""A confirmed in-footprint raster MetPy result can be a real background RF feature."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.station_rf_pchip_background import METPY, METPY_NAME
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_batch021_history_output_directions import graph, run
from test_batch048_actual_station_rf_and_gap_roles import rf,V,T
from test_batch024_prior_exact_spatial import backend_report


def setup():
    c,d,o,_,_=rf()
    ys=np.linspace(d.lat.values[0]+.021,d.lat.values[-1]-.033,4)
    xs=np.linspace(d.lon.values[0]+.026,d.lon.values[-1]-.019,4)
    coords=xr.Dataset(coords=dict(lat=ys,lon=xs),attrs=dict(crs='EPSG:4326',source_id='actual-distinct-in-hull-model-centres'))
    yy,xx=np.meshgrid(np.linspace(ys[0],ys[-1],5),np.linspace(xs[0],xs[-1],5),indexing='ij')
    j=np.arange(yy.size)
    obs=pd.DataFrame(dict(latitude=yy.ravel(),longitude=xx.ravel(),value=7.+.095*j+.23*np.cos(j*.51),
      unit=d[V].attrs['units'],variable=d[V].attrs['physical_variable'],time=pd.Timestamp(T),split='train',qc_flag='VALID',
      station_id=[f'separate-original-controlled-RF-fit-station-{i}' for i in j]))
    obs.attrs.update(o.attrs,source_id='physically-matched-independent-B-fit-model-validation-fixture')
    c=replace(c,sources=(EcoDataBundle(d),),target_lat=tuple(ys),target_lon=tuple(xs),observations=obs,auxiliaries=(),
        parameters=dict(observation_crs='EPSG:4326',target_grid=coords,allow_training=True))
    return c,d,obs,coords


A=('A',METPY,['source:0'],{})
B=('B','fusion.station_rf_background',['A'],{})


def test_exact_A_changes_actual_RF_predictor_and_B_output_no_pchip_forgery():
    c,raw,o,_=setup()
    result=run(c,graph(A,B))
    out=result.data.dataset
    proof=backend_report(result,B[1])
    assert proof['actual_upstream_metpy_background_used'] is True
    assert proof['separate_original_measurements'] is True
    assert 'actual_upstream_pchip_background_used' not in proof and proof['features']==[METPY_NAME]
    assert backend_report(result,METPY)['boundary_extended_pixels']==0
    changed=raw.copy(deep=True);changed[V].values[2,2]+=1.15
    other=run(replace(c,sources=(EcoDataBundle(changed),)),graph(A,B)).data.dataset
    assert abs(other[V]-out[V]).max().item()>.01
    assert out.time.values==T and out[V].attrs['source_role']=='model_estimate'
    with xr.open_dataset(BytesIO(artifact(out,'MetPy-model-feature-RF-result.nc',V)[0][1])) as nc:
        np.testing.assert_array_equal(nc[V],out[V])
        assert nc.time.values==T


@pytest.mark.parametrize('fault,msg',[('out','without boundary extension'),('held','original train stations'),
                                     ('off-clock','exact-UTC'),('raw-bypass','covariate grid')])
def test_exact_metpy_model_feature_scope_rejects_missing_or_wrong_physical_support(fault,msg):
    c,d,o,g=setup();plan=graph(A,B)
    if fault=='out':
        y=tuple(np.linspace(float(d.lat.min())-.025,float(d.lat.max())+.027,len(g.lat)))
        c=replace(c,target_lat=y,parameters={**c.parameters,'target_grid':g.assign_coords(lat=list(y))})
    elif fault=='held':
        c=replace(c,observations=o.assign(partition='holdout'))
    elif fault=='off-clock':
        c=replace(c,observations=o.assign(time=o.time+pd.Timedelta(hours=1)))
    elif fault=='raw-bypass':
        plan=graph(('B',B[1],['source:0'],{}))
    with pytest.raises(ValueError,match=msg):run(c,plan)
