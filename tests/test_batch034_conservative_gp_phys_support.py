"""Point-conditioned GP values are not measured destination cell means."""
from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run

V='pm25'; T=np.datetime64('2025-03-26T13:08:00','ns'); UNIT='ug m-3'


def native():
    lat=30.+np.arange(8)*.08; lon=110.+np.arange(8)*.08
    y,x=np.indices((8,8)); values=8.1+.19*y+.31*x+.05*x*y
    d=xr.Dataset({V:(('lat','lon'),values,dict(units=UNIT,physical_variable='pm25_mass_concentration',data_kind='continuous',
         spatial_semantics='cell_mean',time_basis='UTC',temporal_semantics='instantaneous'))},
        coords=dict(lat=lat,lon=lon,time=xr.DataArray(T,attrs={'timezone':'UTC'})),
        attrs=dict(crs='EPSG:4326',source_id='verified-independent-native-area-model',time_basis='UTC',source_role='model_estimate'))
    def area(ds):
        for axis in ('lat','lon'):
            v=ds[axis].values;h=(v[1]-v[0])/2
            name=axis+'_bounds'
            ds[name]=((axis,'bounds'),np.column_stack((v-h,v+h)))
            ds[axis].attrs['bounds']=name
        return ds
    d=area(d)
    coarse_lat=lat.reshape(4,2).mean(axis=1); coarse_lon=lon.reshape(4,2).mean(axis=1)
    fine_target_lat=np.linspace(coarse_lat[0]+.018,coarse_lat[-1]-.018,4)
    fine_target_lon=np.linspace(coarse_lon[0]+.02,coarse_lon[-1]-.02,4)
    target=xr.Dataset(coords=dict(lat=fine_target_lat,lon=fine_target_lon),attrs={'crs':'EPSG:4326'})
    obs=pd.DataFrame(dict(latitude=[30.08,30.16,30.22,30.37],longitude=[110.13,110.28,110.17,110.386],
        value=[8.9,9.3,10.7,10.8],unit=UNIT,variable='pm25_mass_concentration',time=[pd.Timestamp(T)]*4,
        split='train',qc_flag='VALID',station_id=[f'actual-distinct-pm-site-{i}' for i in range(4)]))
    obs.attrs.update(source_id='actual-separate-pm-instruments',source_role='measured',temporal_semantics='instantaneous',
                     time_basis='UTC',crs='EPSG:4326')
    return d,obs,tuple(coarse_lat),tuple(coarse_lon),target


def test_060_actual_native_area_aggregation_to_gp_is_causal_but_not_another_area():
    d,obs,py,px,target=native()
    cfg=dict(observation_crs='EPSG:4326',gp_length_scale_m=10500.,gp_signal_std=.9,gp_noise_std=.23,target_grid=target)
    c=AlgorithmContext((EcoDataBundle(d),),V,'continuous',py,px,observations=obs,model_constraints={'unit':UNIT},parameters=cfg)
    a=('area','spatial.conservative',['source:0'],{})
    b=('posterior','fusion.gp_residual',['area'],{})
    old=run(c,graph(a)).data.dataset
    assert old[V].attrs['spatial_semantics']=='cell_mean' and np.isfinite(old[V]).all()
    actual=run(c,graph(a,b)).data.dataset
    np.testing.assert_array_equal(actual.lat,target.lat);np.testing.assert_array_equal(actual.lon,target.lon)
    assert actual[V].attrs['spatial_semantics']=='grid_estimate'
    assert actual.background_value.attrs['spatial_semantics']=='grid_estimate'
    assert actual[V].attrs['areal_support_status']=='unverified_centre_estimate'
    np.testing.assert_allclose(actual.background_value,old[V].interp(lat=target.lat,lon=target.lon),atol=1e-12,rtol=0)
    np.testing.assert_allclose(actual[V],actual.background_value+actual.residual_correction,atol=1e-12,rtol=0)
    moved=d.copy(deep=True);moved[V].values[4:6,4:6]+=1.2
    from_a=run(replace(c,sources=(EcoDataBundle(moved),)),graph(a,b)).data.dataset
    other=obs.copy(deep=True);other.loc[0,'value']+=.8
    from_b=run(replace(c,observations=other),graph(a,b)).data.dataset
    da=float(abs(from_a[V]-actual[V]).max());db=float(abs(from_b[V]-actual[V]).max())
    assert da>.1 and db>.1 and actual.time.values==T
    wrong=platform_registry().get('spatial.regrid.conservative').compatibility(replace(c,sources=(EcoDataBundle(actual),)))
    assert not wrong.eligible and 'cell_mean' in str(wrong.reasons)
    # On the truly identical native nominal axes only the unchanged ancillary
    # background may still claim the original cell support.
    same=run(replace(c,parameters={**cfg,'target_grid':None}),graph(a,b)).data.dataset
    assert same.background_value.attrs['spatial_semantics']=='cell_mean' and same[V].attrs['spatial_semantics']=='grid_estimate'
    netcdf(actual,V)
    print(json.dumps(dict(case=60, A_actual_area_only_effect_ug_m3=da, B_independent_points_effect_ug_m3=db,
                          misleading_destination_area_refused=True, exact_utc_and_netcdf=True)))
