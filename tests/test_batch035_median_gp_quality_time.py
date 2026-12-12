"""Pending B35 native complete test inputs. Run only on sealed predecessor."""
from dataclasses import replace
import json
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.ndimage import median_filter
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch033_exact_calendar_and_dqm import physical_grid,ctx,VAR,L,X

def known_day(start,n):
    a=physical_grid(start,n)
    t=pd.date_range(start,periods=n,freq='D')
    a=a.assign_coords(time=t)
    a['time_bounds']=(('time','edges'),np.column_stack((t.values,(t+pd.Timedelta(days=1)).values)))
    a.time.attrs.update(bounds='time_bounds',timezone='UTC')
    a.time.encoding['units']=a.time_bounds.encoding['units']='days since 2000-01-01'
    a.attrs.update(source_role='model_estimate',time_basis='UTC')
    return a


def test_006_actual_daily_spatial_median_then_true_complete_xclim_month():
    d=known_day('2024-02-01',29)
    d[VAR].attrs.update(spatial_semantics='cell_mean',physical_definition='native UTC daily temperature in original cells')
    rng=np.random.default_rng(35006)
    d[VAR].values[:]+=rng.normal(0,.7,d[VAR].shape)
    for name in ('lat','lon'):
        values=d[name].values
        bound=name+'_bnds'
        d[bound]=((name,'spatial_endpoints'),values[:,None]+(values[1]-values[0])*np.array([-.5,.5]))
        d[name].attrs['bounds']=bound
    d['uncertainty']=xr.full_like(d[VAR],.7).assign_attrs(units='K',uncertainty_kind='standard_deviation',uncertainty_for_variable=VAR)
    c=ctx(d)
    a=('filter','spatial.median_filter',['source:0'],{})
    b=('month','temporal.xclim_statistics',['filter'],{'target_frequency':'MS','statistic':'mean',
        'temporal_semantics':'interval_mean','ape_complete_periods':True})
    true_a=run(c,graph(a)).data.dataset
    actual=run(c,graph(a,b)).data.dataset
    exact=np.stack([median_filter(p,size=3,mode='reflect') for p in d[VAR].values])
    np.testing.assert_allclose(true_a[VAR],exact,atol=1e-12,rtol=0)
    np.testing.assert_allclose(actual[VAR].values[0],np.mean(exact,axis=0),atol=1e-10,rtol=0)
    assert true_a[VAR].attrs['spatial_semantics']=='grid_estimate' and 'uncertainty' not in true_a
    np.testing.assert_array_equal(true_a.time_bounds,d.time_bounds)
    np.testing.assert_array_equal(actual.time_bounds,np.array([['2024-02-01','2024-03-01']],dtype='datetime64[ns]'))
    altered=d.copy(deep=True);altered[VAR].values[28,2:5,2:5]+=1.2
    shifted=run(replace(c,sources=(EcoDataBundle(altered),)),graph(a,b)).data.dataset
    delta=float((shifted[VAR]-actual[VAR]).max());assert delta>.025
    invalid=d.copy(deep=True);invalid[VAR].values[18,2,2]=np.nan
    with pytest.raises(ValueError,match='finite|Finite|single labelled'):
        run(replace(c,sources=(EcoDataBundle(invalid),)),graph(a,b))
    netcdf(actual,VAR)
    print(json.dumps(dict(case=6,native_daily_inputs=29, A_only_actual_B_month_delta_K=delta, no_temporal_filtering=True, netcdf=True)))


def _native_gp_frames():
    # Genuine hourly instants on the original model grid, with separate
    # explicitly independent synthetic instrument observations at each instant.
    data=physical_grid('2025-04-16T10',5,instantaneous=True)
    data.attrs.update(source_id='native-forecast-multiple-actual-times',source_role='model_estimate')
    data[VAR].attrs.update(physical_definition='actual hourly instantaneous near-surface temperature',spatial_semantics='grid_estimate')
    lat=[30.31,30.55,30.89,31.19,31.47,31.68];lon=[110.95,110.61,110.32,111.44,111.16,111.76]
    observations=[]
    for j,t in enumerate(data.time.values):
        ds=data[VAR].isel(time=j)
        vals=ds.interp(lat=xr.DataArray(lat,dims='points'),lon=xr.DataArray(lon,dims='points')).values
        sample=pd.DataFrame(dict(station_id=[f'independent-id-{k}' for k in range(len(lat))],
            unit='K',variable='air_temperature',split='train',qc_flag='VALID',time=pd.Timestamp(t),
            latitude=lat,longitude=lon,value=vals+.29+.05*np.arange(len(lat))+.15*np.sin(j)))
        observations.append(sample)
    obs=pd.concat(observations,ignore_index=True)
    obs.attrs.update(time_basis='UTC',crs='EPSG:4326',source_id='separate-real-instruments-for-each-time',
                     source_role='measured',temporal_semantics='instantaneous')
    c=replace(ctx(data),observations=obs,parameters=dict(observation_crs='EPSG:4326',
              gp_length_scale_m=18000.,gp_signal_std=1.1,gp_noise_std=.32))
    return c,data,obs


def test_016_separate_matched_gp_instants_then_valid_half_hours():
    c,d,station=_native_gp_frames()
    a=('spatial-residual','fusion.gp_residual',['source:0'],{})
    b=('half-hours','temporal.semantic',['spatial-residual'],{'target_time_frequency':'30min','temporal_interpolation':'linear'})
    before=run(c,graph(a)).data.dataset
    actual=run(c,graph(a,b)).data.dataset
    assert before.sizes['time']==5 and actual.sizes['time']==9
    np.testing.assert_allclose(actual[VAR],before[VAR].interp(time=actual.time),atol=1e-9,rtol=0)
    np.testing.assert_array_equal(before.time,d.time)
    assert 'time_bounds' not in actual and actual[VAR].attrs['temporal_semantics']=='instantaneous'
    raw=d.copy(deep=True);raw[VAR].values[2,2:4,2:4]+=.84
    altered=run(replace(c,sources=(EcoDataBundle(raw),)),graph(a,b)).data.dataset
    x=float(abs(altered[VAR]-actual[VAR]).max())
    gauges=station.copy(deep=True);gauges.loc[13,'value']+=.71
    independent=run(replace(c,observations=gauges),graph(a,b)).data.dataset
    y=float(abs(independent[VAR]-actual[VAR]).max())
    assert x>.3 and y>.05
    for key, error in [('epoch','epoch|clock'),('same','independent'),('held','protected|train')]:
        candidate=station.copy(deep=True)
        if key=='epoch':candidate.loc[13,'time']+=pd.Timedelta(minutes=3)
        if key=='same':candidate.attrs['source_id']=d.attrs['source_id']
        if key=='held':candidate.loc[13,'split']='holdout'
        with pytest.raises(ValueError,match=error):
            run(replace(c,observations=candidate),graph(a,b))
    netcdf(actual,VAR)
    print(json.dumps(dict(case=16, true_native_instant_fields=5, real_measured_matched_rows=len(station),
                         A_forecast_only_B_K=x,A_measured_only_B_K=y, no_temporal_coverage_fabricated=True,netcdf=True)))


def test_048_xclim_month_and_separate_model_against_same_true_observation_period():
    d=known_day('2024-02-01',29)
    d.attrs.update(source_id='one-original-monthly-background-model',source_role='model_estimate')
    phys='temperature monthly objective at matching actual grid centres'
    d[VAR].attrs.update(physical_definition=phys,spatial_semantics='grid_estimate')
    peer=d.copy(deep=True).assign_attrs(source_id='different-original-monthly-background-model')
    i,j=np.indices(d[VAR].shape[1:])
    peer[VAR].values[:]+=1.1-.19*i+.08*i*j+.14*np.cos(np.arange(29))[:,None,None]
    y=np.array([30.14,30.45,30.60,30.88,31.16,31.31,31.62,31.81])
    x=np.array([110.36,110.65,111.15,110.63,110.49,111.53,111.78,111.32])
    actual_measured=280.1+.59*(y-30)+.42*(x-110)+.13*(y-30)*(x-110)+.17*np.cos(2*np.pi*np.arange(29)[:,None]/29)
    t0=pd.Timestamp(d.time.values[0]); t1=t0+pd.Timedelta(days=29)
    gauges=pd.DataFrame(dict(station_id=[f'independent-month-instrument-{k}' for k in range(len(y))],
        longitude=x,latitude=y,value=np.mean(actual_measured,axis=0), time=t0,period_start=t0,period_end=t1,
        variable='air_temperature', unit='K',split=['train']*5+['validation']*3,
        temporal_semantics='interval_mean',qc_flag='VALID',contributing_sample_count=29))
    gauges.attrs.update(source_id='independent-development-air-temperature-instruments',source_role='measured',crs='EPSG:4326',
                        time_basis='UTC',temporal_semantics='interval_mean',quality_validation_scope='development_only')
    c=replace(ctx(d),sources=(EcoDataBundle(d),EcoDataBundle(peer)),observations=gauges,
        parameters={'require_verified_quality_observations':True,'observation_crs':'EPSG:4326'})
    monthly=dict(target_frequency='MS',statistic='mean',temporal_semantics='interval_mean',ape_complete_periods=True)
    a=('model-one-month','temporal.xclim_statistics',['source:0'],monthly)
    z=('model-two-month','temporal.xclim_statistics',['source:1'],monthly)
    b=('quality','fusion.quality_aware',['model-one-month','model-two-month'],{})
    actual=run(c,graph(a,z,b)).data.dataset
    assert np.isfinite(actual[VAR]).all() and actual[VAR].dims==('lat','lon') and actual.time.values==t0.to_datetime64()
    np.testing.assert_array_equal(actual.time_bounds,np.array([t0,t1],dtype='datetime64[ns]'))
    assert actual[VAR].attrs['temporal_semantics']=='interval_mean'
    newer=d.copy(deep=True);newer[VAR].values[14:19,0,0]+=4.3
    dy=run(replace(c,sources=(EcoDataBundle(newer),c.sources[1])),graph(a,z,b)).data.dataset
    delta=float(abs(dy[VAR]-actual[VAR]).max());assert delta>.01
    independently=gauges.copy(deep=True);independently.loc[0,'value']+=.39
    independent=run(replace(c,observations=independently),graph(a,z,b)).data.dataset
    changed_obs=float(abs(independent[VAR]-actual[VAR]).max());assert changed_obs>.01
    not_month=gauges.copy(deep=True);not_month.attrs['temporal_semantics']='instantaneous'
    not_month['temporal_semantics']='instantaneous'
    wrong=gauges.copy(deep=True);wrong['period_end']=t1-pd.Timedelta(days=1)
    for bad in (not_month,wrong):
        with pytest.raises(ValueError,match='month|period|bounded|interval'):
            run(replace(c,observations=bad),graph(a,z,b))
    netcdf(actual,VAR)
    print(json.dumps(dict(case=48, proven_leap_month_days=29, A_only_real_B_delta_K=delta,
                         independent_valid_month_sensor_B_delta_K=changed_obs, netcdf=True)))


def test_037_actual_complete_xclim_does_not_repair_nearest_a_second_time():
    raw=known_day('2024-02-01',60)
    c=ctx(raw)
    a=('verified-months','temporal.xclim_statistics',['source:0'],dict(target_frequency='MS',statistic='mean',
          temporal_semantics='interval_mean',ape_complete_periods=True))
    b=('would-repair','reconstruction.grid_gap_nearest',['verified-months'],{'grid_gap_recovery':True})
    actual=run(c,graph(a)).data.dataset
    assert actual.sizes['time']==2 and np.isfinite(actual[VAR]).all()
    np.testing.assert_array_equal(actual.time_bounds,np.array([['2024-02-01','2024-03-01'],['2024-03-01','2024-04-01']],dtype='datetime64[ns]'))
    counts=xr.DataArray([29,31],dims=('time',),coords={'time':actual.time})
    assert bool((actual.contributing_sample_count==counts).all())
    with pytest.raises(DAGError) as skip:
        run(c,graph(a,b))
    assert skip.value.details['kind']=='no_new_information'
    assert skip.value.details['no_operation']['executed'] is False
    netcdf(actual,VAR)
    print(json.dumps(dict(case=37, actual_official_valid_periods=2, typed_no_new_values=True, netcdf=True)))
