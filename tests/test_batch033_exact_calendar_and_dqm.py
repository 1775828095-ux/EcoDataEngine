"""Verified DQM, interval-aware calendar support, and their actual consumers."""
from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest

from ecodata.core.schemas import EcoDataBundle
from ecodata.algorithms.dag import DAGError
from test_batch021_history_output_directions import graph, netcdf, run
from test_batch027_affine_and_eqm_physical_routes import physical_grid, calibration, pair, VAR, L, X
from test_raster_pchip_scoped_interval import ctx
from test_batch015_coarse_consistency_exact_interval import fixture as coarse_case

DQM = "bias.xsdba_dqm"
XCLIM = "temporal.xclim_statistics"
SEMANTIC = "temporal.semantic"


def modify(c, d):
    return replace(c, sources=(EcoDataBundle(d), *c.sources[1:]))


def test_011_dqm_actual_matched_history_then_exact_six_hour_temperature():
    hist, ref, app = physical_grid("2022-06-01",240), physical_grid("2022-06-01",240,reference=True), physical_grid("2025-07-01",48)
    c = replace(ctx(app),parameters=pair(app,hist,ref))
    a,b = calibration(DQM), ("six-hour", SEMANTIC, ["bias"], {"target_time_frequency":"6h"})
    fit = run(c, graph(a)).data.dataset
    out = run(c, graph(a, b)).data.dataset
    assert out.attrs['bias_adjustment_applied'] == DQM
    np.testing.assert_allclose(out[VAR],fit[VAR].values.reshape(8,6,len(L),len(X)).mean(axis=1),rtol=0,atol=1e-10)
    edges = app.time_bounds.values.reshape(8,6,2)
    np.testing.assert_array_equal(out.time_bounds,np.column_stack((edges[:,0,0],edges[:,-1,1])))
    raw_mean = app[VAR].values.reshape(8,6,len(L),len(X)).mean(axis=1)
    assert float(abs(out[VAR]-raw_mean).max()) > 1.0
    raw = app.copy(deep=True); raw[VAR].values[7,2,3] += .83
    native_shift = (run(modify(c,raw),graph(a)).data.dataset[VAR]-fit[VAR]).values
    delta = (run(modify(c,raw),graph(a,b)).data.dataset[VAR]-out[VAR]).values
    # DQM detrends/project-applies the whole 48-hour development window;
    # a single changed raw donor can affect several times at its own cell.
    assert {tuple(index[1:]) for index in np.argwhere(abs(delta)>1e-10)} == {(2,3)}
    assert delta[1,2,3]>.05
    np.testing.assert_allclose(delta,native_shift.reshape(8,6,len(L),len(X)).mean(axis=1),atol=1e-10,rtol=0)
    netcdf(out,VAR)
    print(json.dumps(dict(case=11, independent_earlier_UTC_pairs=240, later_native_hours=48,
        exact_bounded_windows=8, B_perturbed_six_hour_K=float(delta[1,2,3]), netcdf=True)))


def test_056_actual_hourly_utc_to_daily_to_xclim_leap_month_temperature():
    d = physical_grid("2024-02-01",29*24)
    d.time.encoding["units"] = d.time_bounds.encoding["units"] = "hours since 2024-02-01"
    a = ("days",SEMANTIC,["source:0"],{"target_time_frequency":"D"})
    b = ("month",XCLIM,["days"],{"target_frequency":"MS","statistic":"mean",
                                "temporal_semantics":"interval_mean","ape_complete_periods":True})
    c = ctx(d)
    ap = run(c,graph(a)).data.dataset
    full = run(c,graph(a,b)).data.dataset
    assert ap.sizes['time']==29 and full.sizes['time']==1 and full[VAR].attrs['units']=='K'
    np.testing.assert_array_equal(ap.time.values,pd.date_range('2024-02-01',periods=29).values)
    assert full.time_bounds.values[0].tolist() == np.array(['2024-02-01','2024-03-01'],dtype='datetime64[ns]').tolist()
    np.testing.assert_allclose(full[VAR].values[0],d[VAR].values.mean(axis=0),rtol=0,atol=1e-9)
    altered = d.copy(deep=True); altered[VAR].values[-3,2,3] += 2.1
    shift = (run(modify(c,altered),graph(a,b)).data.dataset[VAR]-full[VAR]).values
    assert np.argwhere(abs(shift)>1e-10).tolist()==[[0,2,3]]
    np.testing.assert_allclose(shift[0,2,3],2.1/(29*24),rtol=0,atol=1e-10)
    with pytest.raises(ValueError,match="complet|coverage|daily|interval"):
        run(modify(c,d.isel(time=slice(24,None))),graph(a,b))
    netcdf(full,VAR)
    print(json.dumps(dict(case=56, hours=696, daily_derived=29, actual_complete_february=True,
        only_leap_day_hour_A_affects_B_K=float(shift[0,2,3]), netcdf=True)))


def test_016_complete_single_coarse_projection_cannot_supply_a_daily_series():
    data,ref,c,p = coarse_case(24)
    # This valid aggregate represents one whole day, not 24 daily values.
    ref.time_bounds.values[1] = data.time_bounds.values[-1,1]
    a0 = dict(p['nodes'][0],parameters={'target_time_frequency':'D'})
    a = p['nodes'][1]
    p = dict(nodes=[a0,a],output=a['id'])
    native=run(c,p).data.dataset
    assert native.time.ndim==0 and np.isfinite(native.aod).all()
    np.testing.assert_array_equal(native.time_bounds,ref.time_bounds)
    netcdf(native,'aod')
    b = dict(id='month',algorithm=XCLIM,parents=[a['id']],parameters={
             'target_frequency':'MS','statistic':'mean','temporal_semantics':'interval_mean','ape_complete_periods':True})
    with pytest.raises((DAGError,ValueError),match="daily|time|dimension") as blocked:
        run(c,dict(nodes=[*p['nodes'],b],output='month'))
    print(json.dumps(dict(case=16, physical_single_day_projection=True, earlier_days_fabricated=False,
        monthly_refused=str(blocked.value), native_product_NetCDF=True)))


def test_016_independent_true_daily_coarse_qp_then_xclim_month_preserves_daily_support():
    import xarray as xr
    from ecodata.algorithms.raster_reconstruction_task import overlap_weights

    hourly,ref,c,p = coarse_case(30*24)
    hourly=hourly.assign_coords(time=hourly.time.values-np.timedelta64(30,'D'))
    hourly.time_bounds.values[:]-=np.timedelta64(30,'D')
    hourly.time.attrs.update(timezone='UTC',bounds='time_bounds')
    yy,xx=np.indices((4,4)); hrs=np.arange(30*24)[:,None,None]
    hourly.aod.values[:]=.23+.012*yy+.024*xx+.002*yy*xx+.035*np.sin(hrs*.028)
    hourly.attrs['source_role']='model_estimate'
    stamps=hourly.time.values[::24]
    grid=ref.drop_vars(['time_bounds','time']).expand_dims(time=stamps).copy(deep=True)
    k=np.arange(len(stamps))[:,None,None]
    grid.aod.values[:]=ref.aod.values+.025*np.sin(k*.27)
    grid['time_bounds']=(('time','bnds'),np.column_stack((stamps,stamps+np.timedelta64(1,'D'))))
    grid.time.attrs.update(timezone='UTC',bounds='time_bounds')
    c=replace(c,sources=(EcoDataBundle(hourly),),parameters={'coarse_reference':grid})
    day=('daily',SEMANTIC,['source:0'],{'target_time_frequency':'D'})
    qp=('qp','raster_task.coarse_consistency',['daily'],{})
    month=('month',XCLIM,['qp'],dict(target_frequency='MS',statistic='mean',temporal_semantics='interval_mean',ape_complete_periods=True))
    earlier=run(c,graph(day,qp)).data.dataset
    product=run(c,graph(day,qp,month)).data.dataset
    assert product.sizes['time']==1 and earlier.sizes['time']==30
    np.testing.assert_array_equal(earlier.time_bounds,grid.time_bounds)
    y=overlap_weights(np.arange(31,33.1,.5),[31.,32.,33.],True)
    x=overlap_weights(np.arange(110,112.1,.5),[110.,111.,112.])
    def area(z):
        return y@z@x.toarray().T
    for d in range(30):
        np.testing.assert_allclose(area(earlier.aod.values[d]),grid.aod.values[d],rtol=0,atol=1e-6)
    np.testing.assert_allclose(product.aod.values[0],earlier.aod.values.mean(axis=0),rtol=0,atol=1e-10)
    alternate=hourly.copy(deep=True);alternate.aod.values[10,1,0]+=.32
    moved=run(modify(c,alternate),graph(day,qp,month)).data.dataset
    delta=(moved.aod-product.aod).values[0]
    assert float(delta[1,0])>.00029
    np.testing.assert_allclose(area(delta),0.,rtol=0,atol=1e-7)
    peer=grid.copy(deep=True);peer.aod.values[0,0,0]+=.063
    observed=run(replace(c,parameters={'coarse_reference':peer}),graph(day,qp,month)).data.dataset
    np.testing.assert_allclose(area((observed.aod-product.aod).values[0]),[[.063/30,0],[0,0]],rtol=0,atol=1e-6)
    late=grid.assign_attrs(split='holdout')
    with pytest.raises(ValueError,match='Locked scoring'):
        run(replace(c,parameters={'coarse_reference':late}),graph(day,qp,month))
    altered=grid.copy(deep=True);altered.time_bounds.values[-1,1]-=np.timedelta64(12,'h')
    with pytest.raises(ValueError,match='midnight UTC|matching actual'):
        run(replace(c,parameters={'coarse_reference':altered}),graph(day,qp,month))
    netcdf(product,'aod')
    print(json.dumps(dict(case=16, native_matched_coarse_days=30, A_coarse_change_moves_B=float(delta[1,0]),
        B_output_monthly_recomputed=True, false_coverage_and_held_data_refused=True, native_product_NetCDF=True)))


def test_046_dqm_projection_only_on_explicit_nonnegative_pm25_and_real_day():
    unit = "µg/m³"
    def day(start,n,reference=False,application=False):
        native = physical_grid(start,n,reference=reference)
        stamp = pd.date_range(start,periods=n,freq='D')
        native = native.assign_coords(time=stamp)
        native['time_bounds'] = (('time','edges'),np.column_stack((stamp.values,(stamp+pd.Timedelta(days=1)).values)))
        native.time.attrs.update(bounds='time_bounds',timezone='UTC')
        native.time.encoding['units']=native.time_bounds.encoding['units']='days since 2000-01-01'
        y,x=np.indices((len(L),len(X))); k=np.arange(n)[:,None,None]
        concentrations=.8+.12*y+.07*x+.22*np.sin(k*.32)+.04*np.cos(k*.81+x)
        if not reference:
            concentrations=concentrations+3.4
        if application:
            concentrations=.95+.09*y+.06*x+.14*np.sin(k*.19)+.09*np.cos(k*.17+x)
            concentrations[15,3,3]=6.0
        native[VAR].values[:]=concentrations
        native[VAR].attrs.update(units=unit,physical_variable='pm25_mass_concentration',
                                 physical_definition='daily mean PM2.5 concentration at each actual non-areal grid centre')
        return native
    orig,peer,app=day('2023-05-10',80),day('2023-05-10',80,reference=True),day('2025-05-10',42,application=True)
    base=replace(ctx(app),target_lat=tuple(L),target_lon=tuple(X),parameters=pair(app,orig,peer),
                 model_constraints={'unit':unit,'nonnegative':True})
    a=calibration(DQM)
    take=('choose','bridge.select_time',['bias'],{'timestamps':[str(app.time.values[15])]})
    proj=('project','raster_task.nonnegative',['choose'],{})
    without=replace(base,model_constraints={'unit':unit})
    fitted=run(without,graph(a,take)).data.dataset[VAR].values[0]
    out=run(base,graph(a,take,proj)).data.dataset
    assert np.count_nonzero(fitted<0)>0 and np.count_nonzero(fitted>0)>0
    np.testing.assert_allclose(out[VAR],np.maximum(fitted,0),rtol=0,atol=1e-10)
    np.testing.assert_array_equal(out.time_bounds,app.time_bounds.isel(time=15))
    with pytest.raises(ValueError,match='explicitly nonnegative'):
        run(without,graph(a,take,proj))
    changed=app.copy(deep=True);changed[VAR].values[15,3,3]+=.6
    another=run(modify(base,changed),graph(a,take,proj)).data.dataset
    shift = float((another[VAR]-out[VAR]).values[3,3]); assert shift>.3
    netcdf(out,VAR)
    print(json.dumps(dict(case=46, early_independent_pairs=80, negative_before_projection=int(np.count_nonzero(fitted<0)),
        actual_retained_math_B_move_ug_m3=shift, preserved_utc_window=True, wrong_consent_rejected=True, netcdf=True)))
