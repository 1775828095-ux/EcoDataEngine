"""Check complete meaningful downstream no-ops, not fake extra passes."""
from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch033_exact_calendar_and_dqm import ctx,physical_grid,VAR


def test_034_complete_official_months_have_no_true_forest_gaps():
    raw=physical_grid('2024-02-01',60)
    time=pd.date_range('2024-02-01',periods=60,freq='D')
    raw=raw.assign_coords(time=time)
    raw['time_bounds']=(('time','edges'),np.column_stack((time.values,(time+pd.Timedelta('1D')).values)))
    raw.time.attrs.update(timezone='UTC',bounds='time_bounds')
    c=ctx(raw)
    a=('months','temporal.xclim_statistics',['source:0'],{'target_frequency':'MS','statistic':'mean',
        'temporal_semantics':'interval_mean','ape_complete_periods':True})
    b=('fill','reconstruction.prior_grid_forest',['months'],{'grid_predictor_features':['covariate']})
    monthly=run(c,graph(a)).data.dataset
    np.testing.assert_array_equal(monthly.time.values,time[[0,29]].values)
    assert np.isfinite(monthly[VAR]).all()
    np.testing.assert_allclose(monthly[VAR].values,np.stack((raw[VAR].values[:29].mean(axis=0),
                                                              raw[VAR].values[29:].mean(axis=0))),rtol=0,atol=1e-10)
    old=pd.date_range('2023-01-01',periods=12,freq='MS').append(pd.DatetimeIndex(monthly.time.values))
    u,w=np.indices(raw[VAR].shape[1:]); f=8+.12*u+.15*w+np.arange(len(old))[:,None,None]*.06
    calibrated=(272.5+.54*f);calibrated[-2:]=np.nan
    aux=xr.Dataset({'training_target':(('time','lat','lon'),calibrated,dict(split='train',units='K')),
        'covariate':(('time','lat','lon'),f,dict(feature_role='covariate',units='1'))},
        coords=dict(time=old,lat=raw.lat,lon=raw.lon),attrs={'training_end':'2023-12-01'})
    with pytest.raises(DAGError) as blocked:
        run(replace(c,auxiliaries=(aux,)),graph(a,b))
    assert blocked.value.details['kind']=='no_new_information'
    assert blocked.value.details['no_operation']['cells_to_reconstruct']==0
    missing=raw.copy(deep=True);missing[VAR].values[28,2,2]=np.nan
    with pytest.raises(ValueError,match='Missing/invalid samples'):
        run(replace(c,sources=(EcoDataBundle(missing),)),graph(a,b))
    netcdf(monthly,VAR)
    print(json.dumps(dict(case=34, true_complete_leap_days=60, actual_official_CF_months=2,
                         B_did_not_train_or_invent_gaps=True, netcdf=True)))


def test_091_actual_dated_normalized_categories_are_not_clipped_again():
    r=physical_grid('2024-01-01',3,instantaneous=True)
    y,x=np.indices((6,6))
    r[VAR].values[:]=(x[None]+y[None]+np.arange(3)[:,None,None])%3
    r[VAR].attrs.update(units='1',physical_variable='land_cover_category',data_kind='categorical',spatial_semantics='category')
    ly=tuple(r.lat.values.reshape(3,2).mean(axis=1));lx=tuple(r.lon.values.reshape(3,2).mean(axis=1))
    target=xr.Dataset(coords=dict(lat=list(ly),lon=list(lx)),attrs={'crs':'EPSG:4326'})
    c=replace(ctx(r),semantic_type='categorical',target_lat=ly,target_lon=lx,
              model_constraints={'unit':'1','nonnegative':True},parameters={'target_grid':target})
    a=('fractions','spatial.xarray_fractions',['source:0'],{})
    b=('downstream','constraint.series_nonnegative',['fractions'],{})
    actual=run(c,graph(a)).data.dataset
    np.testing.assert_allclose(actual[VAR].sum('category'),1.,atol=1e-10)
    np.testing.assert_array_equal(actual.time,r.time)
    with pytest.raises(DAGError) as skipped:
        run(c,graph(a,b))
    assert skipped.value.details['kind']=='no_new_information'
    assert skipped.value.details['no_operation']['retained_values']==actual[VAR].size
    plain=replace(c,sources=(EcoDataBundle(actual),),semantic_type='continuous')
    controlled=run(plain,graph((*b[:2],['source:0'],{}))).data.dataset
    np.testing.assert_array_equal(controlled[VAR],actual[VAR])
    netcdf(actual,VAR)
    print(json.dumps(dict(case=91, unchanged_values=actual[VAR].size,
                         typed_live_B_skipped=True, detached_not_typed=True, netcdf=True)))
