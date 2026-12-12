from dataclasses import replace
import numpy as np
import pytest
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import median_filter
import xarray as xr
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch024_prior_exact_spatial import backend_report
from test_batch047_root_physical_pairs import VAR,log
from test_batch048_actual_station_rf_and_gap_roles import rf,V,T
from test_batch050_joint_rf_and_detail_sample_statistics import grid
from test_batch050_native_station_rf_roles import test_native_live_forest_is_resampled_to_other_actual_centres as native_centres
from test_batch050_verified_detail_targets_and_background_noops import A,detail_setup
from test_batch052_station_rf_point_and_raster_chain import data,S,B


@pytest.mark.parametrize("case,op",[(75,"raster_task.spatial.bilinear"),(80,"raster_task.spatial.xarray_cubic")])
def test_weather_native_distinct_raster_in_hull(case,op):
    native_centres("weather",op)


@pytest.mark.parametrize("case,group,stat",[(8,"weather","max"),(14,"joint","mean"),(55,"background","min"),(95,"weather","min")])
def test_rf_actual_new_estimate_bins_are_not_measured_areas(case,group,stat):
    c,d,o,cov,_=rf()
    opt={**c.parameters,"feature_groups":{group:list(cov.data_vars)}}
    c=replace(c,parameters=opt)
    a=("A","fusion.station_rf_"+group,["source:0"],{})
    b=("B","spatial.xarray_"+stat,["A"],{})
    g=grid(d)
    q=replace(c,parameters={**opt,"target_grid":g})
    original=run(c,graph(a)).data.dataset
    answer=run(q,graph(a,b)).data.dataset
    np.testing.assert_allclose(answer[V],getattr(np,stat)(original[V].values.reshape(3,2,3,2),axis=(1,3)),atol=1e-10,rtol=0)
    assert answer[V].attrs["spatial_statistic"]=="sample_"+stat
    assert answer[V].attrs["spatial_semantics"]=="grid_estimate"
    if stat=="mean":
        with pytest.raises(ValueError,match="unverified destination area"):
            run(q,graph(a,(b[0],b[1],b[2],{"ape_complete_cells":True})))
    p=o.copy(deep=True);p.loc[6:10,"value"]+=.83
    shifted=run(replace(q,observations=p),graph(a,b)).data.dataset
    delta=float(abs(shifted[V]-answer[V]).max())
    assert delta>.2
    netcdf(answer,V)
    log(case=case,A_only=delta,NC=True)


def test_032_060_live_joint_numeric_to_approved_point_and_new_independent_grid():
    c,d,o,g=data("joint")
    a=("A","fusion.station_rf_joint",["source:0"],{})
    raw=run(c,graph(a)).data.dataset
    pts=c.sources[1].dataset
    s=run(c,graph(a,S))
    one=s.data.dataset
    assert backend_report(s,S[1])["sampled_live_joint_rf"]
    np.testing.assert_allclose(one[V],raw[V].interp(lat=pts.lat,lon=pts.lon),rtol=0,atol=1e-10)
    full=run(c,graph(a,S,B))
    two=full.data.dataset
    x,y=np.meshgrid(g.lon.values,g.lat.values)
    ref=LinearNDInterpolator(np.column_stack([one.lon,one.lat]),one[V].values)(x,y)
    np.testing.assert_allclose(ref,two[V],rtol=0,atol=1e-10)
    p=o.copy(deep=True);p.loc[6:10,"value"]+=.83
    assert float(abs(run(replace(c,observations=p),graph(a,S,B)).data.dataset[V]-two[V]).max())>.25
    assert float(abs(run(replace(c,observations=p),graph(a,S)).data.dataset[V]-one[V]).max())>.25
    assert one[V].attrs["spatial_semantics"]=="point_estimate"
    assert two[V].attrs["spatial_semantics"]=="grid_estimate"
    assert backend_report(full,B[1])["used_modeled_points_not_observations"]
    for bad in (pts.assign_attrs(split="holdout"),pts.assign_coords(time=T+np.timedelta64(11,"m"))):
        with pytest.raises(ValueError):
            run(replace(c,sources=(c.sources[0],EcoDataBundle(bad),c.sources[2])),graph(a,S,B))
    netcdf(one,V);netcdf(two,V)


def test_065_and_070_detail_local_median_and_sample_max_keep_derived_support():
    c,d,t=detail_setup()
    a=run(c,graph(A)).data.dataset
    s=("selected","bridge.select_time",[A[0]],{"timestamps":[str(t[2])]})
    b=("median","spatial.median_filter",[s[0]],{})
    med=run(c,graph(A,s,b)).data.dataset
    np.testing.assert_allclose(med[VAR],median_filter(a[VAR].isel(time=2).values,size=3,mode="reflect"),atol=1e-10,rtol=0)
    assert med[VAR].attrs["spatial_statistic"]=="local_sample_median"
    qq=replace(c,parameters={**c.parameters,"target_grid":grid(d)})
    bb=("max","spatial.xarray_max",[A[0]],{})
    z=run(qq,graph(A,bb)).data.dataset
    np.testing.assert_allclose(z[VAR],a[VAR].values.reshape(6,3,2,3,2).max((2,4)),rtol=0,atol=1e-10)
    assert z[VAR].attrs["spatial_statistic"]=="sample_max" and z[VAR].attrs["spatial_semantics"]=="grid_estimate"
    netcdf(med,VAR);netcdf(z,VAR)
