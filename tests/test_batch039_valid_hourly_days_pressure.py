"""B39 candidate witnesses: never run early against an unsealed source."""
from dataclasses import replace
import json
import numpy as np
import pytest
import xarray as xr
from scipy.interpolate import RegularGridInterpolator

from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch027_affine_and_eqm_physical_routes import physical_grid
from test_batch035_median_gp_quality_time import known_day,ctx,VAR


def test_001_native_actual_half_day_mean_alias_then_xclim():
    d=physical_grid('2024-02-03T00',12)
    origin=np.datetime64('2024-02-03T00','ns')
    ticks=origin+np.arange(12)*np.timedelta64(12,'h')
    d=d.assign_coords(time=ticks)
    d['time_bounds']=(('time','edges'),np.column_stack((ticks,ticks+np.timedelta64(12,'h'))))
    d.time.attrs.update(bounds='time_bounds',time_basis='UTC',timezone='UTC')
    d[VAR].attrs['physical_definition']='Native actual 12-hour mean air temperature'
    a=('A','temporal.semantic_resample',['source:0'],{'target_time_frequency':'1D'})
    b=('B','temporal.xclim_statistics',['A'],{'target_frequency':'3D','statistic':'mean','temporal_semantics':'interval_mean','ape_complete_periods':True})
    c=ctx(d)
    first=run(c,graph(a)).data.dataset
    final=run(c,graph(a,b))
    out=final.data.dataset
    np.testing.assert_allclose(first[VAR],d[VAR].values.reshape(6,2,*d[VAR].shape[1:]).mean(axis=1),atol=1e-9,rtol=0)
    np.testing.assert_allclose(out[VAR],d[VAR].values.reshape(2,6,*d[VAR].shape[1:]).mean(axis=1),atol=1e-9,rtol=0)
    np.testing.assert_array_equal(out.time_bounds,[[ticks[0],ticks[6]],[ticks[6],ticks[-1]+np.timedelta64(12,'h')]])
    shifted=d.copy(deep=True);shifted[VAR].values[1,2,2]+=1.8
    alter=run(replace(c,sources=(EcoDataBundle(shifted),)),graph(a,b)).data.dataset
    diff=(alter[VAR]-out[VAR]).values
    assert np.argwhere(abs(diff)>1.e-9).tolist()==[[0,2,2]] and diff[0,2,2]==pytest.approx(.3)
    assert [step["algorithm"] for step in final.report["graph"]["nodes"]]==["temporal.semantic_resample","temporal.xclim_statistics"]
    netcdf(out,VAR)
    without_last_native_half_day=d.isel(time=slice(None,-1))
    with pytest.raises(ValueError):
        run(replace(c,sources=(EcoDataBundle(without_last_native_half_day),)),graph(a,b))
    print(json.dumps(dict(case=1,only_A_one_actual_half_day_B_K=.3,netcdf=True)))


def test_012_exact_true_utc_a_estimate_then_registered_bilinear_wrapper():
    d=physical_grid("2024-02-17T08",7,instantaneous=True)
    t=d.time.values
    requests=t[[1,2,4]]+np.timedelta64(30,"m")
    picked=requests[1]
    y=tuple((d.lat.values[:-1]+d.lat.values[1:])/2);x=tuple((d.lon.values[:-1]+d.lon.values[1:])/2)
    c=replace(ctx(d),target_lat=y,target_lon=x,parameters={"raster_target_times":list(map(str,requests))})
    a=("A","temporal.raster_linear",["source:0"],{})
    take=("exact","bridge.select_time",["A"],{"timestamps":[str(picked)]})
    b=("B","raster_task.spatial.bilinear",["exact"],{})
    actual=run(c,graph(a,take,b))
    out=actual.data.dataset
    q=np.stack(np.meshgrid(y,x,indexing="ij"),axis=-1)
    expected=RegularGridInterpolator((d.lat,d.lon),(.5*(d[VAR].values[2]+d[VAR].values[3])))(q)
    assert out.time.values==picked and "time_bounds" not in out
    np.testing.assert_allclose(out[VAR],expected,atol=1.e-9,rtol=0)
    bump=d.copy(deep=True);bump[VAR].values[2,2,2]+=1.6;bump[VAR].values[6]+=10
    moved=run(replace(c,sources=(EcoDataBundle(bump),)),graph(a,take,b)).data.dataset
    delta=(moved[VAR]-out[VAR]).values
    assert np.count_nonzero(abs(delta)>1.e-9)==4 and delta[1,1]==pytest.approx(.2)
    assert [row["algorithm"] for row in actual.report["graph"]["nodes"]]==["temporal.raster_linear","bridge.select_time","raster_task.spatial.bilinear"]
    with pytest.raises(ValueError):
        run(c,graph(a,("exact","bridge.select_time",["A"],{"timestamps":[str(picked+np.timedelta64(1,'m'))]}),b))
    netcdf(out,VAR)
    print(json.dumps(dict(case=12,only_A_original_donor_after_selected_real_UTC_and_new_grid_K=.2,netcdf=True)))


def test_056_native_model_pressure_calendar_means_preserve_real_layer():
    d=known_day("2024-02-13",6)
    p=np.array([1000., 900., 800.])
    attrs=d[VAR].attrs.copy(); attrs["physical_definition"]="Original full UTC day modeled air temperature at each native pressure"
    before=d[VAR].values
    z=before[:,None]+(p[None,:,None,None]-875.)*.023
    d=d.assign_coords(pressure=xr.DataArray(p,dims="pressure",
                     attrs={"units":"hPa","standard_name":"air_pressure","positive":"down","axis":"Z"}))
    d[VAR]=(("time","pressure","lat","lon"),z,attrs)
    c=ctx(d)
    a=("A","vertical.metpy",["source:0"],{"vertical_coordinate":"pressure","target_levels":[875.]})
    b=("B","temporal.xclim_statistics",["A"],{"target_frequency":"3D","statistic":"mean","temporal_semantics":"interval_mean","ape_complete_periods":True})
    before_a=run(c,graph(a)).data.dataset
    actual=run(c,graph(a,b)).data.dataset
    assert actual.pressure.item()==875. and actual.pressure.attrs["units"]=="hPa"
    p1=(.75*d[VAR].isel(pressure=1)+.25*d[VAR].isel(pressure=2)).values
    np.testing.assert_allclose(before_a[VAR].squeeze("pressure"),p1,atol=1.e-9,rtol=0)
    x=actual[VAR].squeeze("pressure") if "pressure" in actual[VAR].dims else actual[VAR]
    np.testing.assert_allclose(x,p1.reshape(2,3,*p1.shape[1:]).mean(axis=1),atol=1.e-9,rtol=0)
    q=d.copy(deep=True);q[VAR].values[1,1,2,2]+=1.2
    shifted=run(replace(c,sources=(EcoDataBundle(q),)),graph(a,b)).data.dataset
    delta=(shifted[VAR]-actual[VAR]).values.squeeze()
    assert delta[0,2,2]==pytest.approx(.3) and np.max(abs(delta[1]))<1.e-10
    np.testing.assert_array_equal(actual.time_bounds,[[d.time_bounds.values[0,0],d.time_bounds.values[2,1]],
                                                    [d.time_bounds.values[3,0],d.time_bounds.values[5,1]]])
    netcdf(actual,VAR)
    for unusable in ("m","1","unrecognized_native_pressure_unit"):
        no_meaning=d.copy(deep=True)
        no_meaning.pressure.attrs["units"]=unusable
        with pytest.raises(ValueError,match="requires a physical pressure unit"):
            run(replace(c,sources=(EcoDataBundle(no_meaning),)),graph(a,b))
    alias=d.copy(deep=True)
    alias.pressure.attrs["units"]="hectopascal"
    live_alias=run(replace(c,sources=(EcoDataBundle(alias),)),graph(a)).data.dataset
    assert live_alias.pressure.item()==875. and live_alias.pressure.attrs["units"]=="hectopascal"
    np.testing.assert_allclose(live_alias[VAR],before_a[VAR],rtol=0,atol=1.e-12)
    print(json.dumps(dict(case=56,legitimate_pressure_hPa=875,A_native_layer_donor_B_calendar_delta_K=.3,netcdf=True)))
