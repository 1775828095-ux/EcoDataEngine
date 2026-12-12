"""Exact B44 root cases: native periods, independent GP, and real arithmetic."""
from dataclasses import replace
import json
import numpy as np
import pytest
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch027_affine_and_eqm_physical_routes import physical_grid
from test_batch035_median_gp_quality_time import ctx,known_day,_native_gp_frames,VAR
from test_batch041_root_verified_calendar_and_nearest import genuine_spatial_bounds,disk_clock

def change(c,d):
    return replace(c,sources=(EcoDataBundle(d),*c.sources[1:]))

def log(**x):
    print(json.dumps(x),flush=True)

def test_006_real_physical_units_then_actual_nearest_grid_recovery():
    d=genuine_spatial_bounds(physical_grid("2025-04-03T00",4))
    d.time.attrs.update(time_basis="UTC",timezone="UTC")
    d[VAR].attrs.update(spatial_semantics="grid_estimate",physical_definition="original UTC hourly air temperature means in K")
    d[VAR].values[2,2,2]=np.nan
    c=replace(ctx(d),parameters={"grid_gap_recovery":True},model_constraints={"unit":"K","output_unit":"degC"})
    a=("A","units.harmonize",["source:0"],{"target_unit":"degC"})
    b=("B","reconstruction.grid_gap_nearest",["A"],{})
    A=run(c,graph(a)).data.dataset
    y=run(c,graph(a,b)).data.dataset
    known=np.isfinite(A[VAR].values)
    np.testing.assert_array_equal(y[VAR].values[known],A[VAR].values[known])
    assert np.isfinite(y[VAR].values[2,2,2]) and y[VAR].attrs["units"]=="degC"
    displaced=d.copy(deep=True)
    for j,k in ((1,2),(3,2),(2,1),(2,3)):
        displaced[VAR].values[2,j,k]+=.49
    z=run(change(c,displaced),graph(a,b)).data.dataset
    assert float((z[VAR]-y[VAR]).values[2,2,2])==pytest.approx(.49)
    np.testing.assert_array_equal(y.time_bounds,d.time_bounds)
    netcdf(y,VAR)
    log(case=6,one_original_gap_only=True,A_donor_only_new_B_degC=.49,netcdf=True)

@pytest.mark.parametrize("i",[41,81])
def test_exact_complete_months_to_legacy_quarter_or_actual_interval_subset(i):
    d=known_day("2024-01-01",91)
    c=ctx(d)
    a=("A","temporal.xclim_statistics",["source:0"],{"target_frequency":"MS","statistic":"mean","ape_complete_periods":True})
    A=run(c,graph(a)).data.dataset
    assert A.sizes["time"]==3
    if i==41:
        b=("B","temporal.semantic",["A"],{"target_time_frequency":"QS"})
        B=run(c,graph(a,b)).data.dataset
        np.testing.assert_allclose(B[VAR].values[0],np.average(A[VAR].values,axis=0,weights=[31,29,31]),atol=1.e-9,rtol=0)
        np.testing.assert_array_equal(B.time_bounds,np.array([["2024-01-01","2024-04-01"]],dtype="datetime64[ns]"))
        edit=d.copy(deep=True);edit[VAR].values[40,2,3]+=9.1
        expected=.1;position=(0,2,3)
        with pytest.raises(ValueError):
            run(change(c,d.isel(time=slice(None,-1))),graph(a,b))
    else:
        t=A.time.values[[0,2]]
        c=replace(c,parameters={"raster_target_times":list(map(str,t))})
        b=("B","temporal.raster_nearest",["A"],{})
        B=run(c,graph(a,b)).data.dataset
        np.testing.assert_array_equal(B[VAR],A[VAR].values[[0,2]])
        np.testing.assert_array_equal(B.time_bounds,A.time_bounds.values[[0,2]])
        edit=d.copy(deep=True);edit[VAR].values[16,2,3]+=3.1;edit[VAR].values[40]+=10
        expected=.1;position=(0,2,3)
        wrong=replace(c,parameters={"raster_target_times":[str(t[0]+np.timedelta64(1,"m"))]})
        with pytest.raises(ValueError):
            run(wrong,graph(a,b))
    R=run(change(c,edit),graph(a,b)).data.dataset
    delta=(R[VAR]-B[VAR]).values
    assert np.argwhere(abs(delta)>1.e-8).tolist()==[list(position)] and delta[position]==pytest.approx(expected)
    assert disk_clock(B)==(True,True)
    netcdf(B,VAR)
    log(case=i,actual_native_month_days=[31,29,31],A_donor_only_new_B_K=.1,raw_netcdf_clock_equal=True,netcdf=True)


def test_061_real_native_bridge_then_bounded_new_nearest():
    raw=genuine_spatial_bounds(physical_grid("2025-03-09T02",7,instantaneous=True))
    raw.time.attrs.update(timezone="UTC",time_basis="UTC")
    t=raw.time.values
    selected=t[[0,1,3,5,6]]
    desired=t[[1,3,5]]+np.timedelta64(23,"m")
    c=replace(ctx(raw),parameters={"raster_target_times":list(map(str,desired))})
    a=("A","bridge.select_time",["source:0"],{"timestamps":list(map(str,selected))})
    b=("B","temporal.raster_nearest",["A"],{})
    y=run(c,graph(a,b)).data.dataset
    np.testing.assert_array_equal(y[VAR],raw[VAR].values[[1,3,5]])
    np.testing.assert_array_equal(y.raster_nearest_original_utc_donor,t[[1,3,5]])
    for axis in ("lat","lon"):
        np.testing.assert_array_equal(y[axis+"_bounds"],raw[axis+"_bounds"])
    p=raw.copy(deep=True);p[VAR].values[3,2,3]+=1.16;p[VAR].values[2]+=99.
    z=run(change(c,p),graph(a,b)).data.dataset
    delta=(z[VAR]-y[VAR]).values
    assert np.argwhere(abs(delta)>1e-10).tolist()==[[1,2,3]] and delta[1,2,3]==pytest.approx(1.16)
    wrong=replace(c,parameters={"raster_target_times":[str(t[0]-np.timedelta64(1,"m")),*map(str,desired)]})
    with pytest.raises(ValueError):
        run(wrong,graph(a,b))
    netcdf(y,VAR)
    log(case=61,only_raw_chosen_A_changes_K=1.16,old_unselected_raw_inert=True,no_outside_native_UTC=True,netcdf=True)


@pytest.mark.parametrize("i",[65,93])
def test_gp_live_independent_epoch_then_valid_temperature_or_ffill(i):
    c,d,obs=_native_gp_frames()
    d=genuine_spatial_bounds(d)
    c=replace(c,sources=(EcoDataBundle(d),),parameters=dict(c.parameters,target_grid=d[["lat_bounds","lon_bounds"]]))
    a=("A","fusion.gp_residual",["source:0"],{})
    A=run(c,graph(a)).data.dataset
    t=d.time.values
    if i==65:
        b=("B","units.harmonize",["A"],{"target_unit":"degC"})
        c=replace(c,model_constraints={"unit":"K","output_unit":"degC"})
        q=2
    else:
        k="raster_successor_target_timestamps"
        b=("B","baseline.temporal_ffill",["A"],{k:[str(t[2]+np.timedelta64(16,"m"))]})
        q=0
    y=run(c,graph(a,b)).data.dataset
    if i==65:
        np.testing.assert_allclose(y[VAR],A[VAR]-273.15,atol=1.e-9,rtol=0)
        assert y[VAR].attrs["units"]=="degC"
        np.testing.assert_array_equal(y["residual_gp_std"],A["residual_gp_std"])
    else:
        np.testing.assert_array_equal(y[VAR].values[0],A[VAR].values[2])
        np.testing.assert_array_equal(y.baseline_ffill_anchor_time,[t[2]])
        assert "residual_gp_std" not in y and "uncertainty_variable" not in y[VAR].attrs
        for axis in ("lat","lon"):
            np.testing.assert_array_equal(y[axis+"_bounds"],d[axis+"_bounds"])
        bad=("B",b[1],b[2],{k:[str(t[0]-np.timedelta64(1,"m"))]})
        with pytest.raises(ValueError):
            run(c,graph(a,bad))
    p=obs.copy(deep=True);p.loc[13,"value"]+=.61
    z=run(replace(c,observations=p),graph(a,b)).data.dataset
    delta=float(abs((z[VAR]-y[VAR]).values[q]).max())
    assert delta>.01
    if i==93:
        late=obs.copy(deep=True);late.loc[19,"value"]+=2.15
        u=run(replace(c,observations=late),graph(a,b)).data.dataset
        np.testing.assert_array_equal(u[VAR],y[VAR])
    netcdf(y,VAR)
    log(case=i,A_station_only_B_difference=delta,preserved_original_units_or_explicit_new_query=True,netcdf=True)
