"""Independent coarse constraints and honest repair targets after native calibrated A."""
from dataclasses import replace
import json
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch015_coarse_consistency_exact_interval import fixture,V
from test_batch027_affine_and_eqm_physical_routes import pair
from test_batch029_grid_gap_qdm import specimen,context,opts

DQM="bias.xsdba_dqm";QDM='bias.xsdba_qdm';AFF='bias.prior_series_affine';MO='bias.prior_series_monthly_ratio';SC='bias.xsdba_scaling'

def change(c,d):return replace(c,sources=(EcoDataBundle(d),))
def log(**items):print(json.dumps(items,default=str))

def test_038_live_eqm_then_metpy_keeps_true_prior_and_interpolates_actual_pressure():
    from test_batch030_eqm_pressure import temperature_profiles,VAR
    from test_raster_pchip_scoped_interval import ctx
    h=temperature_profiles('2022-01-01',168)
    o=temperature_profiles('2022-01-01',168,measured=True)
    d=temperature_profiles('2025-01-01',38)
    eqm='bias.xsdba_eqm'
    A=('A',eqm,['source:0'],dict(nquantiles=10))
    B=('B','vertical.metpy',['A'],dict(vertical_coordinate='pressure',target_levels=[920.,850.],log_vertical=True))
    p=pair(d,h,o)
    c=replace(ctx(d),parameters=p)
    g=graph(A,B)
    actual=run(c,graph(A)).data.dataset
    out=run(c,g).data.dataset
    z=np.log(np.asarray(d.pressure));alpha=(np.log(920.)-z[0])/(z[1]-z[0])
    np.testing.assert_array_equal(out.pressure,[920.,850.])
    assert out.pressure.attrs['units']=='hPa' and actual.attrs['bias_adjustment_applied']==eqm
    np.testing.assert_allclose(out[VAR].isel(pressure=0),(1-alpha)*actual[VAR].values[:,0]+alpha*actual[VAR].values[:,1],atol=2e-10,rtol=0)
    np.testing.assert_array_equal(out.time_bounds,d.time_bounds)
    moved=d.copy(deep=True);moved[VAR].values[7,0,2,2]+=.73
    diff=(run(change(c,moved),g).data.dataset[VAR]-out[VAR]).values
    assert abs(diff[7,0,2,2])>.20 and np.max(abs(diff[:,1]))<1.e-9
    netcdf(out,VAR)
    log(case=38,verdict='N',actual_earlier_native_pressure_hours=len(h.time),actual_later_hours=len(d.time),actual_pressure_hPa=out.pressure.values.tolist(),only_A_moves_B_temperature_K=float(diff[7,0,2,2]),NC=True)
    held=p['training_reference'].assign_attrs(split='holdout')
    with pytest.raises(ValueError,match='split=train|[Pp]rotected|[Ll]ocked'):
        run(replace(c,parameters=dict(p,training_reference=held)),g)
    wrong=p['training_reference'].assign_coords(pressure=p['training_reference'].pressure.assign_attrs(units='Pa'))
    with pytest.raises(ValueError,match='pressure coordinate and unit'):
        run(replace(c,parameters=dict(p,training_reference=wrong)),g)

def _rain_history():
    from test_batch046_actual_rain_nearest_monthly import make
    app,h,o,_=make()
    v='temperature'
    y,x=np.indices(h[v].shape[-2:]); t=np.arange(len(h.time))[:,None,None]
    h[v].values[:]=4.5+.03*(t%31)+.37*y+.24*x+.37*np.sin(.19*t)+.024*y*x
    assert h.attrs['source_id']==app.attrs['source_id']!=o.attrs['source_id']
    np.testing.assert_array_equal(h.time_bounds,o.time_bounds)
    coeff=o[v].groupby('time.month').sum(('time','lat','lon'))/h[v].groupby('time.month').sum(('time','lat','lon'))
    c=dict(calibration_source_id=app.attrs['source_id'],unit='mm/day',training_end=str(h.time.values[-1]))
    return h,o,dict(fitted_state=xr.Dataset(dict(monthly_ratio=coeff,mean_ratio=o[v].sum()/h[v].sum()),attrs=c),
                    prior_resources=dict(historical_simulation=h,training_reference=o))

def _regrid_native_rain():
    from test_batch046_actual_rain_nearest_monthly import make,context
    original,*_=make()
    d=original.isel(time=slice(1,2)).copy(deep=True)
    h,o,p=_rain_history()
    v='temperature';j,i=np.indices(d[v].shape[-2:])
    d[v].values[0]=4.4 +.31*j+.23*i+.036*j*i
    c=context(d,p)
    return d,h,o,p,replace(c,target_lat=tuple(d.lat.values[:-1]+np.diff(d.lat.values)/3),
                           target_lon=tuple(d.lon.values[:-1]+np.diff(d.lon.values)/3)),v

def test_014_complete_older_monthly_correction_then_new_2d_rain_pchip():
    from scipy.interpolate import PchipInterpolator
    d,h,o,p,c,v=_regrid_native_rain()
    A=('A',MO,['source:0'],{})
    B=('B','raster_task.pchip',['A'],{})
    early=p['fitted_state'].monthly_ratio
    assert len(h.time)==365 and early.size==12 and np.all(early>0)
    adjusted=run(c,graph(A)).data.dataset
    np.testing.assert_allclose(adjusted[v],d[v]*float(early.sel(month=d.time.dt.month.item())),rtol=0,atol=1.e-10)
    out=run(c,graph(A,B)).data.dataset
    expected=PchipInterpolator(d.lon,PchipInterpolator(d.lat,adjusted[v].values[0],axis=0)(c.target_lat),axis=1)(c.target_lon)
    np.testing.assert_allclose(out[v],expected,rtol=0,atol=1e-10)
    assert out.time.ndim==0 and out.time.values==d.time.values[0]
    np.testing.assert_array_equal(out.time_bounds,d.time_bounds.values[0])
    mutated=d.copy(deep=True);mutated[v].values[0,2,3]+=.69
    shift=run(change(c,mutated),graph(A,B)).data.dataset
    delta=float(abs(shift[v]-out[v]).max())
    assert delta>.25 and out[v].attrs['spatial_semantics']!='cell_mean'
    netcdf(out,v)
    log(case=14,verdict='N',true_earlier_daily_amount_pairs=len(h.time),complete_month_factors=int(early.size),
        actual_later_scalar_date=str(out.time.values),only_A_changes_new_centre_pchip_mm_day=delta,NC=True)
    with pytest.raises(ValueError, match='held|[Tt]rain|[Pp]rotected'):
        run(replace(c,parameters=dict(p,prior_resources=dict(historical_simulation=h,training_reference=o.assign_attrs(split='holdout')))),graph(A,B))

    stale=p['fitted_state'].copy(deep=True)
    stale.monthly_ratio.values[:]+=.04
    with pytest.raises(ValueError,match='actual earlier global ratios'):
        run(replace(c,parameters=dict(p,fitted_state=stale)),graph(A,B))
