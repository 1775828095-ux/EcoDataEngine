"""Actual physical support witnesses for B48's locked direction order."""
from dataclasses import replace

import numpy as np
import pytest
import xarray as xr
from scipy.ndimage import median_filter

from test_batch047_root_physical_pairs import checked, log, swap, temp
from test_batch035_median_gp_quality_time import VAR, ctx
from test_batch021_history_output_directions import netcdf

def test_006_complete_static_stack_and_independent_native_timed_nearest_are_not_equivalent():
    from test_batch030_stack_physical_temperature_units import fixture, graph as stack_graph, A, B
    p=fixture()
    raw=stack_graph(replace(p,variable="feature_stack",semantic_type="multidimensional_array",model_constraints={}),A)
    v=stack_graph(p,A,B)
    assert raw.feature_stack.dims==("feature","lat","lon") and len(raw.feature)==4
    assert "time" not in v.coords and np.isfinite(v.temperature.values).all()
    assert float(abs(stack_graph(fixture(.79),A,B).temperature-v.temperature).max())>.25
    tune={"grid_gap_recovery":True}
    assert v.temperature.ndim==2
    with pytest.raises(ValueError):
        stack_graph(p,A,B,dict(id="B48",algorithm="reconstruction.grid_gap_nearest",parents=[B["id"]],parameters=tune))
    d=temp("2026-04-10T08",6,point=True)
    d[VAR].values[3,2,2]=np.nan
    live=checked(ctx(d),("native","reconstruction.grid_gap_nearest",["source:0"],tune))
    assert np.isfinite(live[VAR]).all()
    known=np.isfinite(d[VAR].values)
    np.testing.assert_array_equal(live[VAR].values[known],d[VAR].values[known])
    assert np.isfinite(live[VAR].values[3,2,2])
    np.testing.assert_array_equal(live.time,d.time)
    netcdf(live,VAR)
    log(case=6,guarded=True,actual_static_A_is_not_timed_grid=True,netcdf=True)

def seek_bracketed_context():
    d=temp("2026-04-12T10",8,point=True)
    native=d.time.values
    wanted=native[[1,2,5]]+np.timedelta64(19,"m")
    c=replace(ctx(d),parameters={"raster_target_times":list(map(str,wanted))})
    a=("A","temporal.raster_linear",["source:0"],{})
    chosen=("its_actual_clock","bridge.select_time",["A"],{"timestamps":[str(wanted[1])]})
    f=19./60.
    oracle=(1.-f)*d[VAR].values[2]+f*d[VAR].values[3]
    return c,d,native,wanted,a,chosen,oracle

def test_039_actual_linear_precise_intermediate_utc_then_same_slice_median_not_nearest():
    c,d,native,wanted,a,chosen,oracle=seek_bracketed_context()
    b=("B","spatial.median_filter",[chosen[0]],{})
    v=checked(c,a,chosen,b)
    np.testing.assert_allclose(v[VAR],median_filter(oracle,size=3,mode="reflect"),atol=1e-9,rtol=0)
    assert v.time.values==wanted[1] and v.time.ndim==0
    alt=d.copy(deep=True)
    alt[VAR].values[2:4,1:4,1:4]+=1.02
    alt[VAR].values[5]+=44.
    delta=float((checked(swap(c,alt),a,chosen,b)[VAR]-v[VAR]).values[2,2])
    assert delta==pytest.approx(1.02)
    b2=("all_exact_bracketed_rasters",b[1],["A"],{})
    many=checked(c,a,b2)
    np.testing.assert_array_equal(many.time,wanted)
    np.testing.assert_allclose(many[VAR].isel(time=1),v[VAR],atol=1e-9,rtol=0)
    netcdf(v,VAR)
    log(case=39,numeric=True,A_only_native_linear_med_B_K=delta,actual_output_UTC=str(wanted[1]),netcdf=True)

def test_043_actual_linear_precise_intermediate_utc_then_true_other_native_grid():
    c,d,native,wanted,a,chosen,oracle=seek_bracketed_context()
    wantlat=tuple(np.asarray(d.lat)[[1,2,3,4]]+.011)
    wantlon=tuple(np.asarray(d.lon)[[1,2,3]]-.009)
    c=replace(c,target_lat=wantlat,target_lon=wantlon)
    b=("B","raster_task.spatial.nearest",[chosen[0]],{})
    v=checked(c,a,chosen,b)
    np.testing.assert_allclose(v[VAR],oracle[np.ix_([1,2,3,4],[1,2,3])],atol=1e-9,rtol=0)
    assert v.time.values==wanted[1] and v.time.ndim==0
    np.testing.assert_allclose(v.lat,wantlat,atol=0,rtol=0)
    np.testing.assert_allclose(v.lon,wantlon,atol=0,rtol=0)
    alt=d.copy(deep=True)
    alt[VAR].values[2,2,2]+=1.23
    alt[VAR].values[5]+=44.
    delta=float((checked(swap(c,alt),a,chosen,b)[VAR]-v[VAR]).values[1,1])
    assert delta==pytest.approx(1.23*(1.-19./60.))
    wrong=("outsider","bridge.select_time",["A"],{"timestamps":[str(wanted[1]+np.timedelta64(1,"s"))]})
    with pytest.raises(ValueError):
        checked(c,a,wrong,("B",b[1],[wrong[0]],{}))
    netcdf(v,VAR)
    log(case=43,numeric=True,A_only_native_linear_spatial_nearest_B_K=delta,actual_output_UTC=str(wanted[1]),netcdf=True)

def test_012_distinct_bracketed_temporal_and_native_cubic_holes():
    d=temp("2026-04-14T11",7,point=True)
    d[VAR].attrs.update(spatial_semantics="cell_mean",physical_definition="area-average temperature at the original UTC instant")
    # The temporal method may fill the first hole, but has no support for the
    # second cell. B must use real A output, not fill via an unrelated source.
    d[VAR].values[3,2,1]=np.nan
    d[VAR].values[:,2,2]=np.nan
    c=replace(ctx(d),parameters={"grid_gap_recovery":True},target_lat=None,target_lon=None)
    a=("A","baseline.temporal_linear",["source:0"],{})
    b=("B","reconstruction.grid_gap_cubic",["A"],{}) # platform infers bounded original gap from A receipt
    av=checked(c,a)
    assert av[VAR].values[3,2,1]==pytest.approx(.5*(d[VAR].values[2,2,1]+d[VAR].values[4,2,1]))
    assert np.isnan(av[VAR].values[:,2,2]).all()
    out=checked(c,a,b)
    known=np.isfinite(av[VAR].values)
    np.testing.assert_array_equal(out[VAR].values[known],av[VAR].values[known])
    assert np.isfinite(out[VAR].values[:,2,2]).all()
    q=d.copy(deep=True)
    q[VAR].values[2,2,1]+=1.17
    q[VAR].values[4,2,1]+=1.17
    az=checked(swap(c,q),a)
    assert float((az[VAR]-av[VAR]).values[3,2,1])==pytest.approx(1.17)
    delta=float((checked(swap(c,q),a,b)[VAR]-out[VAR]).values[3,2,2])
    assert abs(delta)>.02
    assert "time_bounds" not in out
    np.testing.assert_array_equal(out.time,d.time)
    np.testing.assert_array_equal(out[VAR+"__recovered"],av[VAR+"__recovered"])
    np.testing.assert_array_equal(out.grid_gap_recovered,~known)
    assert out[VAR].attrs["areal_support_status"]=="unverified_centre_estimate"
    detached=("B",b[1],["source:0"],{"grid_gap_recovery":True,"grid_gap_interior_only":True})
    with pytest.raises(ValueError):
        checked(swap(c,av),detached)
    shifted=replace(c,target_lon=tuple(d.lon.values+.004),target_lat=tuple(d.lat.values))
    with pytest.raises(ValueError,match="original fixed native footprint"):
        checked(shifted,a,b)
    edge=d.copy(deep=True);edge[VAR].values[:,0,0]=np.nan
    with pytest.raises(ValueError,match="distinct temporal and spatial gaps"):
        checked(swap(c,edge),a,b)
    netcdf(out,VAR)
    log(case=12,numeric=True,A_filled_donor_affects_distinct_B_cubic_hole_K=delta,netcdf=True)

def test_045_true_fractions_then_bilinear_of_entire_closed_vector_only():
    from test_batch042_category_fractions_raster_nonnegative_noop import ctx as land_case,V
    from test_batch041_root_verified_calendar_and_nearest import genuine_spatial_bounds
    d=genuine_spatial_bounds(land_case().sources[0].dataset)
    d.attrs["source_role"]="measured"
    c=swap(land_case(),d)
    # Target contains true centres strictly interior to the grid of A fractions.
    x=np.asarray(c.target_lat);y=np.asarray(c.target_lon)
    x2=tuple((x[:-1]+x[1:])/2);y2=tuple((y[:-1]+y[1:])/2)
    support=xr.Dataset(coords=dict(lat=x,lon=y),attrs=dict(crs="EPSG:4326"))
    c=replace(c,target_lat=x2,target_lon=y2,parameters={**c.parameters,"target_grid":support})
    a=("A","spatial.xarray_fractions",["source:0"],{})
    av=checked(c,a)
    assert av[V].dims==("category","time","lat","lon")
    b=("B","spatial.regrid.bilinear",["A"],{})
    out=checked(c,a,b)
    expected=av[V].interp(lat=list(x2),lon=list(y2))
    np.testing.assert_allclose(out[V],expected,atol=1e-9,rtol=0)
    np.testing.assert_allclose(out[V].sum("category"),1.,atol=1e-9,rtol=0)
    assert float(out[V].min())>=0. and float(out[V].max())<=1.
    assert out[V].attrs.get("areal_support_status")!="verified_area_overlap"
    q=d.copy(deep=True)
    q[V].values[0,2:4,2:4]=8.
    alt=checked(swap(c,q),a,b)
    delta=float(np.max(abs(alt[V]-out[V])))
    assert delta>.1
    np.testing.assert_array_equal(alt[V].values[:,1:],out[V].values[:,1:])
    netcdf(out,V)
    log(case=45,numeric=True,convex_category_closure=True,not_a_conservative_claim=True,A_only_B_proportion=delta,netcdf=True)


def test_050_actual_daily_complete_leap_month_then_pressure_interpolation():
    from test_batch035_median_gp_quality_time import known_day
    d=known_day("2024-02-01",29)
    attrs={**d[VAR].attrs,"spatial_semantics":"cell_mean","physical_definition":"actual complete mean air temperature on original pressure surfaces"}
    pressure=np.array([1000.,900.,800.])
    offset=(pressure-875.)[None,:,None,None]
    z=d[VAR].values[:,None]+.021*offset+.0023*np.arange(29)[:,None,None,None]*offset
    d[VAR]=(("time","pressure","lat","lon"),z,attrs)
    d=d.assign_coords(pressure=xr.DataArray(pressure,dims="pressure",
        attrs=dict(units="hPa",standard_name="air_pressure",positive="down",axis="Z")))
    c=ctx(d)
    a=("A","temporal.xclim_statistics",["source:0"],{"target_frequency":"MS","statistic":"mean",
        "temporal_semantics":"interval_mean","ape_complete_periods":True})
    b=("B","vertical.metpy",["A"],{"vertical_coordinate":"pressure","target_levels":[875.]})
    mid=checked(c,a)
    np.testing.assert_allclose(mid[VAR],z.mean(0)[None],atol=1e-9,rtol=0)
    out=checked(c,a,b)
    expected=.75*z[:,1].mean(0)+.25*z[:,2].mean(0)
    np.testing.assert_allclose(out[VAR].values.squeeze(),expected,atol=1e-9,rtol=0)
    np.testing.assert_array_equal(out.time_bounds.values,np.array([["2024-02-01","2024-03-01"]],dtype="datetime64[ns]"))
    alt=d.copy(deep=True);alt[VAR].values[10,1,2,2]+=2.9
    changed=(checked(swap(c,alt),a,b)[VAR]-out[VAR]).values.squeeze()
    assert changed[2,2]==pytest.approx(.075)
    with pytest.raises(ValueError):
        checked(swap(c,d.isel(time=slice(1,None))),a,b)
    netcdf(out,VAR)
    log(case=50,numeric=True,actual_native_complete_UTC_days=29,output_air_pressure_hPa=875,
        A_only_single_native_daily_K_to_B_selected_pressure_K=float(changed[2,2]),netcdf=True)
