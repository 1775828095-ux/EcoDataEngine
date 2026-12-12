"""Distinguish geometry from downstream use of numeric model values."""
from dataclasses import replace
import json
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,run,netcdf
from test_batch035_median_gp_quality_time import known_day,ctx,VAR


def gauges(epoch,semantics):
    lat=[30.18,30.45,30.71,30.93,31.30,31.56,31.83,31.72]
    lon=[110.19,111.44,110.88,110.42,111.05,111.78,110.21,111.12]
    y=np.asarray(lat)-30.;x=np.asarray(lon)-110.
    # Independently declared physical K instrument observations at the given
    # real sites and support, not copies of the current model pixels.
    base=281.+.46*y+.61*x+.10*x*y+.04*np.arange(len(y))
    if semantics=='interval_mean':
        operation=base+.61*np.cos(np.arange(29)[:,None]*(2*np.pi/29))
        base=operation.mean(axis=0)
    rows=pd.DataFrame(dict(latitude=lat,longitude=lon,value=base,unit='K',variable='air_temperature',
        station_id=[f'native-independent-site-{i}' for i in range(len(base))],
        time=pd.Timestamp(epoch),split='train',qc_flag='VALID'))
    rows.attrs.update(source_role='measured',source_id='independent-verified-temperature-stations',
                     temporal_semantics=semantics,crs='EPSG:4326',time_basis='UTC')
    if semantics=='interval_mean':
        rows['period_start']=pd.Timestamp(epoch)
        rows['period_end']=pd.Timestamp(epoch)+pd.Timedelta(days=29)
    return rows


MONTH=('month','temporal.xclim_statistics',['source:0'],{'target_frequency':'MS','statistic':'mean',
           'temporal_semantics':'interval_mean','ape_complete_periods':True})


def test_095_official_real_month_is_geometry_only_for_station_universal():
    daily=known_day('2024-02-01',29)
    independent=gauges(daily.time.values[0],'interval_mean')
    c=replace(ctx(daily),observations=independent,parameters={'observation_crs':'EPSG:4326'})
    b=('station','station.pykrige_universal',['month'],{})
    y=run(c,graph(MONTH)).data.dataset
    assert int(y.contributing_sample_count.max())==29 and np.isfinite(y[VAR]).all()
    whole=run(c,graph(MONTH,b)).data.dataset
    data=daily.copy(deep=True);data[VAR].values[:]+=.73
    ca=replace(c,sources=(EcoDataBundle(data),))
    a=run(ca,graph(MONTH)).data.dataset
    np.testing.assert_allclose(a[VAR]-y[VAR],.73,rtol=0,atol=1e-9)
    only=run(ca,graph(MONTH,b)).data.dataset
    np.testing.assert_array_equal(only[VAR],whole[VAR])
    obs=independent.copy(deep=True);obs.value+=.62
    other=run(replace(c,observations=obs),graph(MONTH,b)).data.dataset
    np.testing.assert_allclose(other[VAR]-whole[VAR],.62,rtol=0,atol=1e-7)
    netcdf(whole,VAR)
    print(json.dumps(dict(case=95, real_official_month_days=29,A_only_B_numeric_effect=0.,
                         independently_measured_month_only_B_K=.62, NetCDF=True)))


def test_096_actual_native_idw_snapshot_cannot_supply_official_month():
    tt=np.datetime64('2025-07-01T13:00','ns')
    native=known_day('2025-07-01',1).isel(time=0).drop_vars('time_bounds').assign_coords(time=tt)
    native.time.attrs.update(time_basis='UTC',timezone='UTC')
    native[VAR].attrs.update(temporal_semantics='instantaneous')
    independent=gauges(tt,'instantaneous')
    c=replace(ctx(native),observations=independent,parameters={'observation_crs':'EPSG:4326'})
    a=('location','raster_task.fusion.idw',['source:0'],{})
    # A raster wrapper models native centres and does not reinterpret a daily
    # accumulated/continuous mean here; the true original input is an instant.
    result=run(c,graph(a)).data.dataset
    assert result.time.ndim==0 and result.time.values==tt
    b=(*MONTH[:2],['location'],MONTH[3])
    with pytest.raises(ValueError,match='time|daily') as no:
        run(c,graph(a,b))
    netcdf(result,VAR)
    print(json.dumps(dict(case=96, single_actual_snapshot_nc=True, no_created_daily_series=True, blocked=str(no.value))))
