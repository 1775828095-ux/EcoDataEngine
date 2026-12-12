"""Candidate verified B34 directions; run only after B33 publish and B34 freeze."""
from dataclasses import replace
import json
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.core.schemas import EcoDataBundle
from ecodata.core.exceptions import ValidationError
from test_batch021_history_output_directions import graph,netcdf,run
from test_raster_pchip_scoped_interval import hour,ctx,VAR


def test_021_actual_cubic_model_recovery_to_offset_units_keeps_support():
    d=hour(4)
    d.attrs['source_id']='actual-native-temperature-model-with-hole'
    d[VAR].attrs['spatial_semantics']='cell_mean'
    for axis in ('lat','lon'):
        values=d[axis].values
        bounds=axis+'_bounds'
        d[bounds]=((axis,'edges'),values[:,None]+(values[1]-values[0])*np.array([-.5,.5]))
        d[axis].attrs['bounds']=bounds
    d[VAR].values[1,2,2]=np.nan
    d['uncertainty']=xr.full_like(d[VAR],.65).assign_attrs(units='K',uncertainty_kind='standard_deviation',uncertainty_for_variable=VAR)
    c=replace(ctx(d),model_constraints={'unit':'K','output_unit':'degC'})
    a=('estimate','reconstruction.grid_gap_cubic',['source:0'],{'grid_gap_recovery':True})
    b=('shift','units.harmonize',['estimate'],{'target_unit':'degC'})
    before=run(replace(c,model_constraints={'unit':'K'}),graph(a)).data.dataset
    after=run(c,graph(a,b)).data.dataset
    np.testing.assert_allclose(after[VAR],before[VAR]-273.15,atol=1e-9,rtol=0)
    assert after.grid_gap_recovered.values.sum()==1 and after.grid_gap_recovered[1,2,2].item()
    assert np.isnan(after.uncertainty.values[1,2,2])
    np.testing.assert_allclose(after.uncertainty.values[~after.grid_gap_recovered.values],.65,atol=1e-9,rtol=0)
    assert after[VAR].attrs['areal_support_status']=='unverified_centre_estimate'
    native=d.copy(deep=True)
    for j,k in ((1,2),(2,1),(3,2),(2,3)): native[VAR].values[1,j,k]+=.8
    another=run(replace(c,sources=(EcoDataBundle(native),)),graph(a,b)).data.dataset
    movement=float(another[VAR].values[1,2,2]-after[VAR].values[1,2,2])
    assert movement>.6
    np.testing.assert_array_equal(after.time_bounds,d.time_bounds)
    netcdf(after,VAR)
    print(json.dumps(dict(case=21, gap_only_moved_C=movement, source_native_CF=True,
                         fractional_temperature_std_unchanged=True, netcdf=True)))


def _timed_independent_sources():
    clock=pd.date_range('2025-04-16T06:00',periods=13,freq='h')
    axes1=(np.linspace(30.1,31.,6),np.linspace(110.2,111.1,6))
    axes2=(np.linspace(30.04,31.07,3),np.linspace(110.13,111.15,3))
    defs={'data_kind':'continuous','physical_variable':'pm25_mass_concentration',
          'physical_definition':'regional modeled PM2.5 surface concentration at actual grid centre',
          'spatial_semantics':'grid_estimate','temporal_semantics':'instantaneous','time_basis':'UTC'}
    def build(t,axes,phase,unit,scale,identifier):
        y,x=axes; m,n=np.meshgrid(y-30,x-110,indexing='ij')
        h=np.asarray((t-clock[0]).total_seconds()/3600.)
        v=scale*(10.2+.42*np.cos(.19*h[:,None,None]+phase)+.12*h[:,None,None]+m+.63*n+.15*m[None]*n[None])
        q=xr.Dataset({VAR:(('time','lat','lon'),v,{**defs,'units':unit})},coords=dict(time=t,lat=y,lon=x),
                     attrs=dict(source_id=identifier, source_role='model_estimate', crs='EPSG:4326',time_basis='UTC'))
        q.time.attrs['timezone']='UTC'
        return q
    fine=build(clock[::2],axes1,.21,'mg m-3',.001,'independent-fine-mass-product')
    coarse=build(clock,axes2,.48,'µg/m³',1.,'independent-coarse-mass-product')
    return fine,coarse,clock,tuple(np.linspace(30.2,30.95,5)),tuple(np.linspace(110.3,111.,5))


def test_093_independent_actual_units_and_visible_residual_keep_same_quantity():
    fine,coarse,t,y,x=_timed_independent_sources()
    c=replace(ctx(fine),sources=(EcoDataBundle(fine),EcoDataBundle(coarse)),
        target_lat=y,target_lon=x,model_constraints={'unit':'mg m-3','output_unit':'µg/m³'},
        parameters={'raster_target_times':[str(i) for i in t[1:-1:2]]})
    a=('units','units.harmonize',['source:0'],{'target_unit':'µg/m³'})
    b=('visible','fusion.visible_anchor_residual',['units','source:1'],{'fine_index':0,'residual_strength':.73})
    actual=run(c,graph(a,b)).data.dataset
    coarse_native=coarse[VAR].interp(lat=fine.lat,lon=fine.lon)
    diff=1000*fine[VAR]-coarse_native.sel(time=fine.time)
    expected=(coarse_native.sel(time=t[1:-1:2])+.73*diff.interp(time=t[1:-1:2])).interp(lat=list(y),lon=list(x))
    np.testing.assert_allclose(actual[VAR],expected,rtol=0,atol=1e-9)
    newer=fine.copy(deep=True);newer[VAR].values[2,1:4,1:4]+=.0009
    changed=run(replace(c,sources=(EcoDataBundle(newer),c.sources[1])),graph(a,b)).data.dataset
    native_delta=float(abs(changed[VAR]-actual[VAR]).max())
    assert native_delta>.22
    spare=coarse.copy(deep=True);spare[VAR].values[3,1:,1:]+=.6
    other=run(replace(c,sources=(c.sources[0],EcoDataBundle(spare))),graph(a,b)).data.dataset
    assert float(abs(other[VAR]-actual[VAR]).max())>.2
    # Even the same numerical scale/definition string is not permission to
    # silently mix physically incompatible units.
    false=coarse.copy(deep=True);false[VAR].attrs['units']='Pa'
    with pytest.raises((ValueError,ValidationError),match='units|physical|definition|单位'):
        run(replace(c,sources=(c.sources[0],EcoDataBundle(false))),graph(a,b))
    netcdf(actual,VAR)
    print(json.dumps(dict(case=93, native_fine_mg_perturbation=.0009, actual_B_effect_ug_m3=native_delta,
                         genuinely_independent_coarse_perturbation=float(abs(other[VAR]-actual[VAR]).max()), netcdf=True)))


def test_013_exact_nearest_true_window_and_independent_earlier_fusion_error():
    current=hour(7)
    current.attrs.update(source_id='first-clock-aware-forecast',source_role='model_estimate')
    current[VAR].attrs['physical_definition']='hourly average dry bulb air temperature at original model centre'
    current[VAR].attrs['time_basis']='UTC'
    ids=(1,3,5)
    query=current.time.values[list(ids)]
    independently=current.isel(time=list(ids)).copy(deep=True)
    independently.attrs.update(source_id='independent-second-foreground-model')
    independently[VAR].values[:]+=.71
    independently['uncertainty']=xr.full_like(independently[VAR],.8).assign_attrs(
        units='K',uncertainty_kind='standard_deviation',uncertainty_for_variable=VAR)
    hist=hour(7)
    t=pd.date_range('2025-04-01',periods=7,freq='h').values
    hist=hist.assign_coords(time=t)
    hist['time_bounds']=(('time','edges'),np.column_stack((t,t+np.timedelta64(1,'h'))))
    hist.time.attrs.update(bounds='time_bounds',timezone='UTC');hist.attrs.update(current.attrs)
    hist[VAR].attrs.update(current[VAR].attrs)
    controls=[];rng=np.random.default_rng(34013)
    a=('actual','temporal.raster_nearest',['source:0'],{})
    b=('fusion','fusion.uncertainty_weighted',['actual','source:1'],{})
    for j in range(24):
        forecast=hist.copy(deep=True)
        std=.43+.021*np.indices(forecast[VAR].shape).sum(axis=0)
        forecast[VAR].values[:]+=rng.normal(0,std)
        h=replace(ctx(forecast),parameters={'raster_target_times':[str(stamp) for stamp in t[list(ids)]]})
        one=run(h,graph(a)).data.dataset
        controls.append(one[VAR].values-hist[VAR].values[list(ids)])
    learned=np.std(controls,axis=0,ddof=1)
    sigma=current.isel(time=list(ids)).rename({VAR:'uncertainty'}).copy(deep=True)
    sigma['uncertainty'].values[:]=learned
    sigma['uncertainty'].attrs.update(uncertainty_kind='standard_deviation')
    sigma.attrs.update(source_id='earlier-independent-error-experiment',ecodata_resource_role='output_uncertainty',
          ecodata_resource_variable=VAR,ecodata_resource_for=current.attrs['source_id'],
          uncertainty_for_algorithm='temporal.raster_nearest',ecodata_resource_provenance='independent_calibration',
          calibration_end='2025-04-01T08:00:00Z')
    p={'raster_target_times':[str(ts) for ts in query], 'workflow_uncertainty_candidates':(sigma,)}
    c=replace(ctx(current),sources=(EcoDataBundle(current),EcoDataBundle(independently)),parameters=p)
    out=run(c,graph(a,b)).data.dataset
    original=current[VAR].values[list(ids)]
    p2=independently[VAR].values
    truth=(original/learned**2+p2/.8**2)/(1/learned**2+1/.8**2)
    np.testing.assert_allclose(out[VAR],truth,rtol=0,atol=1e-10)
    np.testing.assert_array_equal(out.time_bounds,current.time_bounds.isel(time=list(ids)))
    raw=current.copy(deep=True); raw[VAR].values[ids[0],1,2]+=.81; raw[VAR].values[2,1,2]+=12.
    moved=run(replace(c,sources=(EcoDataBundle(raw),c.sources[1])),graph(a,b)).data.dataset
    shift=(moved[VAR]-out[VAR]).values
    assert np.argwhere(abs(shift)>1e-10).tolist()==[[0,1,2]] and .1<shift[0,1,2]<.8
    invalid=sigma.assign_attrs(calibration_end='2025-08-21')
    with pytest.raises(ValueError,match='must precede'):
        run(replace(c,parameters={**p,'workflow_uncertainty_candidates':(invalid,)}),graph(a,b))
    netcdf(out,VAR)
    print(json.dumps(dict(case=13, actual_native_intervals=len(ids),
                         independent_prior_same_recipe_runs=len(controls), actual_changed_B_K=float(shift[0,1,2]),
                         invalid_calibration_refused=True, netcdf=True)))


def test_013_native_known_sigma_when_only_exact_intervals_are_selected():
    timeline=hour(6)
    timeline.attrs.update(source_id='verified-native-a',source_role='simulation')
    sigma=.4+.02*np.indices(timeline[VAR].shape).sum(axis=0)
    timeline['uncertainty']=timeline[VAR].copy(data=sigma).assign_attrs(
        units='K',uncertainty_kind='standard_deviation',uncertainty_for_variable=VAR)
    peer=timeline.isel(time=[0,2,4]).copy(deep=True).assign_attrs(source_id='independent-native-b')
    peer[VAR].values[:]+=.4
    peer['uncertainty'].values[:]=.82
    p={'raster_target_times':[str(t) for t in peer.time.values]}
    c=replace(ctx(timeline),sources=(EcoDataBundle(timeline),EcoDataBundle(peer)),parameters=p)
    a=('exact','temporal.raster_nearest',['source:0'],{})
    b=('weighted','fusion.uncertainty_weighted',['exact','source:1'],{})
    baseline=run(c,graph(a,b)).data.dataset
    weight=sigma[[0,2,4]]
    expected=(timeline[VAR].values[[0,2,4]]/weight**2+peer[VAR].values/.82**2)/(1/weight**2+1/.82**2)
    np.testing.assert_allclose(baseline[VAR],expected,rtol=0,atol=1e-11)
    np.testing.assert_array_equal(baseline.time_bounds,peer.time_bounds)
    bad_peer=peer.copy(deep=True);bad_peer.time_bounds.values[-1,1]-=np.timedelta64(3,'m')
    with pytest.raises(ValueError,match='matching interval'):
        run(replace(c,sources=(c.sources[0],EcoDataBundle(bad_peer))),graph(a,b))
    misleading=timeline.copy(deep=True);misleading['uncertainty'].attrs['uncertainty_for_variable']='not-temperature'
    with pytest.raises(ValueError,match='不确定性|uncertainty'):
        run(replace(c,sources=(EcoDataBundle(misleading),c.sources[1])),graph(a,b))
    duplicate=peer.assign_attrs(source_id=timeline.attrs['source_id'])
    with pytest.raises(ValueError,match='same source'):
        run(replace(c,sources=(c.sources[0],EcoDataBundle(duplicate))),graph(a,b))
    netcdf(baseline,VAR)
