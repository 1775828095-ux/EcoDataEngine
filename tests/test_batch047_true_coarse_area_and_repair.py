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

QDM='bias.xsdba_qdm';AFF='bias.prior_series_affine';MO='bias.prior_series_monthly_ratio';SC='bias.xsdba_scaling'

def change(c,d):return replace(c,sources=(EcoDataBundle(d),))
def log(**items):print(json.dumps(items,default=str))

def coarse_native(start,n):
    d,o,c,_=fixture(n)
    clock=pd.date_range(start,periods=n,freq='D').values
    d=d.assign_coords(time=clock)
    d.time.attrs.update(timezone='UTC',bounds='time_bounds')
    d.time_bounds.values[:]=np.c_[clock,clock+np.timedelta64(1,'D')]
    d.attrs.update(source_role='simulation')
    y,x=np.indices((4,4));t=np.arange(n)[:,None,None]
    d[V].values[:]=.26+.0021*t+.044*y+.050*x+.0013*y*x+.037*np.sin(.19*t)
    sensed=o.drop_vars(['time','time_bounds']).expand_dims(time=clock).copy(deep=True)
    sensed['time_bounds']=(('time','edge'),d.time_bounds.values)
    sensed.time.attrs.update(timezone='UTC',bounds='time_bounds')
    iy,ix=np.indices((2,2))
    sensed[V].values[:]=.33+.0024*t+.092*iy+.101*ix+.038*np.cos(.29*t+.1*ix)
    return d,sensed,change(c,d)

@pytest.mark.parametrize("i,A",[(30,QDM),(46,AFF)])
def test_actual_calibrated_prior_and_coarse_constrained_B_both_ports_numeric(i,A):
    from ecodata.algorithms.raster_reconstruction_task import overlap_weights
    h,_,_=coarse_native('2022-01-01',72)
    app,o,c=coarse_native('2025-01-01',12)
    obs=h.copy(deep=True).assign_attrs(source_id='second-independent-original-native-fine-area-measurement',source_role='measured')
    y,x=np.indices((4,4));t=np.arange(72)[:,None,None]
    obs[V].values[:]=.34+.0029*t+.044*y+.049*x+.0014*y*x+.025*np.cos(.24*t-.1*y)
    assert np.array_equal(h.time_bounds,obs.time_bounds) and obs.attrs['source_id']!=h.attrs['source_id']==app.attrs['source_id']
    if A==QDM:
        p=dict(historical_simulation=h[V].assign_attrs(split='train'),training_reference=obs[V].assign_attrs(split='train'),
               calibration_source_id=h.attrs['source_id'])
    else:
        k,b=np.polyfit(h[V].values.ravel(),obs[V].values.ravel(),1)
        p=dict(fitted_state=xr.Dataset(dict(affine_slope=xr.DataArray(k),affine_intercept=xr.DataArray(b)),
               attrs=dict(calibration_source_id=h.attrs['source_id'],training_end=str(h.time.values[-1]),unit='1')))
    c=replace(c,parameters=dict(p,coarse_reference=o))
    a=('A',A,['source:0'],dict(nquantiles=10) if A==QDM else {});b=('B','raster_task.coarse_consistency',['A'],{})
    out=run(c,graph(a,b)).data.dataset
    wy=overlap_weights(np.arange(31,33.1,.5),[31.,32.,33.],True)
    wx=overlap_weights(np.arange(110,112.1,.5),[110.,111.,112.])
    area=lambda m:np.stack([wy@item@wx.toarray().T for item in m])
    np.testing.assert_allclose(area(out[V]),o[V],atol=1.e-6,rtol=0)
    d=app.copy(deep=True);d[V].values[4,1,0]+=.033
    shift=run(change(c,d),graph(a,b)).data.dataset
    effect=(shift[V]-out[V]).values;assert effect[4,1,0]>.01
    np.testing.assert_allclose(area(effect),0.,atol=1.e-6,rtol=0)
    peer=o.copy(deep=True);peer[V].values[4,0,0]+=.038
    other=run(replace(c,parameters=dict(p,coarse_reference=peer)),graph(a,b)).data.dataset
    np.testing.assert_allclose(area(other[V]-out[V])[4],[[.038,0],[0,0]],atol=1.e-6,rtol=0)
    with pytest.raises(ValueError,match='Locked scoring'):
        run(replace(c,parameters=dict(p,coarse_reference=peer.assign_attrs(split='holdout'))),graph(a,b))
    np.testing.assert_array_equal(out.time_bounds,app.time_bounds)
    netcdf(out,V)
    log(case=i,verdict='N',independent_historical_actual_daily_area_pairs=len(h.time),later_hard_same_daily_coarse_cells=len(app.time),
        A_only_moves_B_fine_AOD=float(effect[4,1,0]),only_B_independent_coarse_measurement_change=.038,
        preserved_true_Area_mean_for_all_frames=True,NC=True)

def test_088_native_scaling_preserves_true_gaps_until_live_bounded_linear_fills_new_values():
    from test_batch029_grid_gap_qdm import data
    app,_,o,_=specimen()
    h=data('2022-06-01',80,'historical_simulation').assign_attrs(source_role='simulation')
    R=h.attrs['source_id'];assert R==app.attrs['source_id']!=o.attrs['source_id']
    v='temperature'
    p=dict(historical_simulation=h[v].assign_attrs(split='train'),training_reference=o[v].assign_attrs(split='train'),calibration_source_id=R)
    a=('A',SC,['source:0'],{})
    b=('B','reconstruction.grid_gap_linear',['A'],opts)
    c=context(app,p)
    front=run(c,graph(a)).data.dataset
    assert np.array_equal(np.isnan(front[v]),np.isnan(app[v]))
    out=run(c,graph(a,b)).data.dataset
    changed=app.copy(deep=True);changed[v].values[5,1:4,1:4]+=.71
    out2=run(change(c,changed),graph(a,b)).data.dataset
    d=float((out2[v]-out[v]).values[5,2,2]);assert abs(d)>.6
    np.testing.assert_array_equal(out.grid_gap_recovered,np.isnan(app[v]))
    np.testing.assert_allclose(out[v].values[np.isfinite(front[v])],front[v].values[np.isfinite(front[v])],atol=1.e-10)
    np.testing.assert_array_equal(out.time_bounds,app.time_bounds)
    netcdf(out,v)
    log(case=88,verdict='N',earlier_independent_daily_K_pairs=len(h.time),real_later_days=len(app.time),genuine_B_new_holes=int(out.grid_gap_recovered.sum()),
        only_A_drives_B_original_gap_K=d,NC=True)

@pytest.mark.parametrize('i,B',[(76,'reconstruction.grid_gap_nearest'),(99,'reconstruction.grid_gap_cubic')])
def test_same_history_calibrates_earlier_native_full_year_then_preserves_known_later_missing_cells(i,B):
    from test_batch046_actual_rain_nearest_monthly import make,context
    def wet(n):
        idx=np.arange(n)[:,None,None];iy,ix=np.indices((6,6))
        return 4.5+.05*(idx%31)+.31*iy+.27*ix+.61*np.sin(.21*idx)+.02*iy*ix
    app,h,o,_=make();v='temperature'
    y,x=np.indices(h[v].shape[-2:]);k=np.arange(len(h.time))[:,None,None]
    h[v].values[:]=4.5+.05*(k%31)+.31*y+.27*x+.61*np.sin(.21*k)+.02*y*x
    assert len(h.time)==365 and o.attrs['source_id']!=h.attrs['source_id']==app.attrs['source_id']
    np.testing.assert_array_equal(h.time_bounds,o.time_bounds)
    ratios=o[v].groupby('time.month').sum(('time','lat','lon'))/h[v].groupby('time.month').sum(('time','lat','lon'))
    state=xr.Dataset(dict(monthly_ratio=ratios),attrs=dict(unit='mm/day',calibration_source_id=app.attrs['source_id'],
        training_end=str(h.time.values[-1])))
    c=context(app,dict(fitted_state=state,prior_resources=dict(historical_simulation=h,training_reference=o)))
    a=('A',MO,['source:0'],{});b=('B',B,['A'],opts)
    front=run(c,graph(a)).data.dataset
    assert np.array_equal(np.isnan(front[v]),np.isnan(app[v]))
    out=run(c,graph(a,b)).data.dataset
    changed=app.copy(deep=True);changed[v].values[7,1:4,1:4]+=.71
    out2=run(change(c,changed),graph(a,b)).data.dataset
    d=float((out2[v]-out[v]).values[7,2,2]);assert d>.5
    np.testing.assert_array_equal(out.grid_gap_recovered,np.isnan(app[v]))
    np.testing.assert_array_equal(out.time_bounds,app.time_bounds)
    np.testing.assert_allclose(out[v].values[np.isfinite(front[v])],front[v].values[np.isfinite(front[v])],atol=1.e-10)
    if i==99:
        with pytest.raises(ValueError,match='original modeled values'):
            run(change(c,front),graph(('B',B,['source:0'],opts)))
        fake=xr.Dataset(dict(monthly_ratio=ratios+.15),attrs=state.attrs)
        with pytest.raises(ValueError,match='actual earlier global ratios'):
            run(replace(c,parameters=dict(c.parameters,fitted_state=fake)),graph(a,b))
        held=o.assign_attrs(split='holdout')
        with pytest.raises(ValueError,match='exclusively split=train|Protected'):
            run(replace(c,parameters=dict(c.parameters,prior_resources=dict(historical_simulation=h,training_reference=held))),graph(a,b))
        unverified=o.assign_coords(lon=o.lon+.003)
        with pytest.raises(ValueError,match='earlier physical geometry'):
            run(replace(c,parameters=dict(c.parameters,prior_resources=dict(historical_simulation=h,training_reference=unverified))),graph(a,b))
        real_other_hour=[]
        for earlier in (h,o):
            shifted_earlier=earlier.copy(deep=True).assign_coords(time=earlier.time.values+np.timedelta64(6,'h'))
            shifted_earlier.time.attrs.update(h.time.attrs)
            shifted_earlier.time_bounds.values[:]+=np.timedelta64(6,'h')
            real_other_hour.append(shifted_earlier)
        with pytest.raises(ValueError,match='complete earlier native days'):
            run(replace(c,parameters=dict(c.parameters,prior_resources=dict(zip(('historical_simulation','training_reference'),real_other_hour)))),graph(a,b))
        border=app.copy(deep=True);border[v].values[7,0,0]=np.nan
        with pytest.raises(ValueError,match='isolated interior'):
            run(change(c,border),graph(a,b))
    netcdf(out,v)
    log(case=i,verdict='N',actual_complete_earlier_rain_year=len(h.time),genuine_bounded_later_grid_holes=int(out.grid_gap_recovered.sum()),
        only_A_donor_drives_actual_B_new_cell_mm_day=d,NC=True)
