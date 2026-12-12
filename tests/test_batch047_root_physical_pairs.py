"""Candidate complete controlled examples; use only with the exact frozen B47 source."""
from dataclasses import replace
import json

import numpy as np
import pytest
from scipy.ndimage import median_filter

from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph, netcdf, run
from test_batch027_affine_and_eqm_physical_routes import physical_grid
from test_batch035_median_gp_quality_time import ctx, VAR
from test_batch041_root_verified_calendar_and_nearest import genuine_spatial_bounds
from test_batch042_category_fractions_raster_nonnegative_noop import ctx as category_case, V as LAND
from test_batch046_semantic_native_hours_cubic_gap import source as semantic_gap_source


def checked(c,*nodes):
    return run(c,graph(*nodes)).data.dataset


def swap(c,d):
    return replace(c,sources=(EcoDataBundle(d),*c.sources[1:]))


def log(**kwargs):
    print(json.dumps(kwargs,sort_keys=True),flush=True)


def temp(start,count,*,point=False):
    d=genuine_spatial_bounds(physical_grid(start,count,instantaneous=point))
    d[VAR].attrs["spatial_semantics"]="grid_estimate"
    d.time.attrs.update(time_basis="UTC",timezone="UTC")
    return d


def test_005_stack_with_complete_physical_channel_is_not_a_raster_clock_or_missing_cube():
    from test_batch030_stack_physical_temperature_units import fixture, graph as stack_graph, A, B
    c=fixture()
    raw=stack_graph(replace(c,variable="feature_stack",semantic_type="multidimensional_array",model_constraints={}),A)
    assert raw.feature_stack.dims==("feature","lat","lon")
    v=stack_graph(c,A,B)
    assert "time" not in v.coords and np.isfinite(v.temperature).all()
    newer=stack_graph(fixture(.65),A,B)
    assert float(abs(newer.temperature-v.temperature).max())>.25
    missing=dict(id="B",algorithm="reconstruction.grid_gap_cubic",parents=[B["id"]],
                 parameters={"grid_gap_recovery":True,"grid_gap_interior_only":True})
    with pytest.raises(ValueError):
        stack_graph(c,A,B,missing)
    from test_batch046_actual_rain_nearest_monthly import make,VAR as R
    d=make()[0].isel(time=slice(3,7)).copy(deep=True)
    fresh=replace(ctx(d),variable=R,parameters={"grid_gap_recovery":True},model_constraints={"unit":"mm/day"})
    bb=(missing["id"],missing["algorithm"],["source:0"],missing["parameters"])
    actual=checked(fresh,bb)
    assert np.isfinite(actual[R]).all() and actual.grid_gap_recovered.sum().item()==1
    netcdf(actual,R)
    log(case=5,guarded=True,actual_static_output_A_and_independent_native_B=True,netcdf=True)


def test_016_true_daily_rain_units_then_cubic_on_same_native_open_cell():
    from test_batch046_actual_rain_nearest_monthly import make,VAR as R
    d=make()[0].isel(time=slice(3,7)).copy(deep=True)
    d[R].values[:]/=10.
    d[R].attrs.update(units="cm/day",physical_definition="Actual native bounded 24-hour model rain expressed as cm per day")
    assert np.argwhere(np.isnan(d[R].values)).tolist()==[[1,2,2]]
    c=replace(ctx(d),variable=R,parameters={"grid_gap_recovery":True},
              model_constraints={"unit":"cm/day","output_unit":"mm/day"})
    a=("A","units.harmonize",["source:0"],{"target_unit":"mm/day"})
    b=("B","reconstruction.grid_gap_cubic",["A"],
       {"grid_gap_recovery":True,"grid_gap_interior_only":True})
    v=checked(c,a)
    assert np.isnan(v[R].values[1,2,2]) and v[R].attrs["units"]=="mm/day"
    np.testing.assert_allclose(v[R],d[R]*10.,atol=1e-9,rtol=0)
    out=checked(c,a,b)
    known=np.isfinite(v[R].values)
    np.testing.assert_array_equal(out[R].values[known],v[R].values[known])
    assert out.grid_gap_recovered.sum().item()==1 and out[R].attrs["units"]=="mm/day"
    other=d.copy(deep=True);other[R].values[1]+=.073
    alt=checked(swap(c,other),a,b)
    change=float((alt[R]-out[R]).values[1,2,2])
    assert change==pytest.approx(.73,abs=1e-6)
    np.testing.assert_array_equal(out.time_bounds,d.time_bounds)
    edge=d.copy(deep=True);edge[R].values[0,0,0]=np.nan
    with pytest.raises(ValueError):
        checked(swap(c,edge),a,b)
    netcdf(out,R)
    log(case=16,numeric=True,A_actual_native_donor_B_delta_mm_per_day=change,netcdf=True)


def test_031_original_gap_repair_then_actual_spatial_nearest_on_a_distinct_native_window():
    d=temp("2025-08-28T10",6)
    d[VAR].values[2,2,2]=np.nan
    wanted_lat=(float(d.lat[1])+.009,float(d.lat[2])+.011,float(d.lat[3])-.012,float(d.lat[4])-.015)
    wanted_lon=(float(d.lon[1])+.008,float(d.lon[2])-.008,float(d.lon[3])+.012)
    c=replace(ctx(d),target_lat=wanted_lat,target_lon=wanted_lon,parameters={"grid_gap_recovery":True})
    a=("A","reconstruction.grid_gap_nearest",["source:0"],{"grid_gap_recovery":True})
    at=("one","bridge.select_time",["A"],{"timestamps":[str(d.time.values[2])]})
    b=("B","raster_task.spatial.nearest",["one"],{})
    out=checked(c,a,at,b)
    upstream=checked(c,a,at)
    np.testing.assert_allclose(out[VAR],np.asarray(upstream[VAR]).reshape(6,6)[np.ix_([1,2,3,4],[1,2,3])],
                               atol=1e-10,rtol=0)
    other=d.copy(deep=True)
    for i,j in [(1,2),(2,1),(2,3),(3,2)]:
        other[VAR].values[2,i,j]+=.92
    alt=checked(swap(c,other),a,at,b)
    assert float((alt[VAR]-out[VAR]).values[1,1])==pytest.approx(.92)
    np.testing.assert_array_equal(out.time_bounds,d.time_bounds.values[2])
    assert out[VAR].attrs["spatial_semantics"]=="grid_estimate"
    with pytest.raises(ValueError):
        checked(c,a,("B",b[1],["A"],{}))
    netcdf(out,VAR)
    log(case=31,numeric=True,A_actual_repaired_donor_B_delta_K=.92,netcdf=True)


def test_047_real_bounded_hourly_means_before_clock_fixed_linear_spatial_gap():
    d=semantic_gap_source()
    c=replace(ctx(d),target_lat=None,target_lon=None)
    a=("A","temporal.semantic",["source:0"],{"target_time_frequency":"2h"})
    b=("B","reconstruction.grid_gap_linear",["A"],
       {"grid_gap_recovery":True,"grid_gap_interior_only":True})
    mid=checked(c,a)
    assert np.argwhere(np.isnan(mid[VAR].values)).tolist()==[[1,2,2]]
    out=checked(c,a,b)
    known=np.isfinite(mid[VAR].values)
    np.testing.assert_array_equal(out[VAR].values[known],mid[VAR].values[known])
    assert out.grid_gap_recovered.sum().item()==1
    other=d.copy(deep=True)
    for i,j in [(1,2),(2,1),(2,3),(3,2)]:
        other[VAR].values[2:4,i,j]+=.82
    diff=float((checked(swap(c,other),a,b)[VAR]-out[VAR]).values[1,2,2])
    assert diff>.4
    np.testing.assert_array_equal(out.time_bounds,mid.time_bounds)
    assert out[VAR].attrs["areal_support_status"]=="unverified_centre_estimate"
    edge=d.copy(deep=True);edge[VAR].values[2:4,0,0]=np.nan
    with pytest.raises(ValueError):
        checked(swap(c,edge),a,b)
    netcdf(out,VAR)
    log(case=47,numeric=True,native_actual_hours=8,A_only_linear_hole_B_K=diff,netcdf=True)


def test_070_exact_native_label_selection_then_real_category_area_fractions():
    c=category_case(); d=genuine_spatial_bounds(c.sources[0].dataset)
    d.attrs["source_role"]="measured"
    c=swap(c,d)
    labels=d.time.values[[1,3]]
    a=("A","bridge.select_time",["source:0"],{"timestamps":list(map(str,labels))})
    b=("B","spatial.xarray_fractions",["A"],{})
    y=checked(c,a,b)
    np.testing.assert_array_equal(y.time,labels)
    assert y[LAND].dims==("category","time","lat","lon")
    np.testing.assert_allclose(y[LAND].sum("category"),1.,atol=1e-10,rtol=0)
    other=d.copy(deep=True)
    other[LAND].values[1,:2,:2]=4.
    other[LAND].values[2,:,:]=8.
    q=checked(swap(c,other),a,b)
    delta=(q[LAND]-y[LAND]).values
    assert float(np.max(abs(delta[:,0])))>.85
    np.testing.assert_array_equal(delta[:,1],0)
    bad=("A",a[1],a[2],{"timestamps":[str(labels[0]+np.timedelta64(13,"m"))]})
    with pytest.raises(ValueError):
        checked(c,bad,b)
    netcdf(y,LAND)
    log(case=70,numeric=True,complete_true_box_land_area=True,A_only_actual_B_fraction_delta=float(np.max(abs(delta))),
        only_real_native_UTC_labels=True,netcdf=True)


def test_084_nearest_true_instants_then_select_one_actual_utc_spatial_median():
    d=temp("2025-09-09T13",7,point=True)
    t=d.time.values
    wanted=t[[1,3,4]]+np.timedelta64(12,"m")
    c=replace(ctx(d),parameters={"raster_target_times":list(map(str,wanted))})
    s=("raw","bridge.select_time",["source:0"],{"timestamps":list(map(str,t[[0,1,3,4,5,6]]))})
    a=("A","temporal.raster_nearest",["raw"],{})
    true=("actual_A_clock","bridge.select_time",["A"],{"timestamps":[str(wanted[1])]})
    b=("B","spatial.median_filter",["actual_A_clock"],{})
    yy=checked(c,s,a,true,b)
    np.testing.assert_allclose(yy[VAR],median_filter(d[VAR].values[3],size=3,mode="reflect"),atol=1e-9,rtol=0)
    q=d.copy(deep=True);q[VAR].values[3,1:4,1:4]+=.84;q[VAR].values[4]+=9.
    z=checked(swap(c,q),s,a,true,b)
    assert float((z[VAR]-yy[VAR]).values[2,2])==pytest.approx(.84)
    assert yy.time.ndim==0 and yy.time.values==wanted[1] and "time_bounds" not in yy
    bad=replace(c,parameters={"raster_target_times":[str(wanted[1]),str(t[-1]+np.timedelta64(1,"m"))]})
    with pytest.raises(ValueError):
        checked(bad,s,a,true,b)
    netcdf(yy,VAR)
    log(case=84,numeric=True,selected_actual_A_UTC_label=str(wanted[1]),no_temporal_mixing=True,
        A_only_donor_B_K=.84,netcdf=True)
