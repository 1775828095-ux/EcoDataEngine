"""B45: actual native supports and distinct clocks, no synthetic support edits."""
from dataclasses import replace
import json
import numpy as np
import pytest
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph,netcdf,run
from test_batch027_affine_and_eqm_physical_routes import physical_grid
from test_batch035_median_gp_quality_time import ctx,known_day,_native_gp_frames,VAR
from test_batch035_native_daily_station_successors import V as RAIN,model
from test_batch041_root_verified_calendar_and_nearest import genuine_spatial_bounds,disk_clock

def replace_source(context,ds):
    return replace(context,sources=(EcoDataBundle(ds),*context.sources[1:]))

def log(**kwargs):
    print(json.dumps(kwargs),flush=True)


def test_001_original_native_rain_projection_then_actual_xclim_rate():
    d,c=model(grid=True)
    d=d.isel(time=slice(0,6)).copy(deep=True)
    d[RAIN].values[:]=.61+np.arange(6)[:,None,None]*.13
    d[RAIN].values[1,0,0]=-.55
    c=replace(c,sources=(EcoDataBundle(d),),model_constraints={"unit":"mm/day","nonnegative":True})
    a=("A","raster_task.nonnegative",["source:0"],{})
    b=("B","temporal.xclim_statistics",["A"],{"statistic":"mean","target_frequency":"3D","temporal_semantics":"rate"})
    A=run(c,graph(a)).data.dataset
    y=run(c,graph(a,b)).data.dataset
    expected=np.maximum(d[RAIN].values,0).reshape((2,3,*d[RAIN].shape[1:])).mean(axis=1)
    np.testing.assert_allclose(y[RAIN],expected,atol=1e-8,rtol=0)
    assert A[RAIN].values[1,0,0]==0 and y[RAIN].attrs["units"]=="mm/day"
    edit=d.copy(deep=True);edit[RAIN].values[1,0,0]=.9
    other=run(replace_source(c,edit),graph(a,b)).data.dataset
    delta=(other[RAIN]-y[RAIN]).values
    assert np.argwhere(abs(delta)>1e-9).tolist()==[[0,0,0]] and delta[0,0,0]==pytest.approx(.30)
    with pytest.raises(ValueError):
        run(replace(c,model_constraints={"unit":"mm/day","nonnegative":False}),graph(a,b))
    netcdf(y,RAIN)
    log(case=1,actual_rate_not_total=True,native_days=6,A_only_B_change_mm_per_day=.3,netcdf=True)


def test_017_actual_calendar_mean_then_true_scoped_nonnegative_numeric_B():
    d=known_day("2024-04-01",6)
    d[VAR].attrs.update(units="ug/m3",physical_variable="mass_concentration_of_pm2p5_ambient_aerosol_in_air",
                        physical_definition="native UTC daily model-mean PM2.5 physical mass concentration")
    d[VAR].values[:]=11.+.4*np.arange(6)[:,None,None]
    d[VAR].values[:3,2,2]=[-.2,-.3,-.4]
    c=replace(ctx(d),target_lat=tuple(d.lat.values),target_lon=tuple(d.lon.values),
              model_constraints={"unit":"ug/m3","nonnegative":True})
    a=("A","temporal.xclim_statistics",["source:0"],{"statistic":"mean","target_frequency":"3D","ape_complete_periods":True})
    A=run(replace(c,model_constraints={"unit":"ug/m3"}),graph(a)).data.dataset
    assert A.sizes["time"]==2
    s=("exact","bridge.select_time",["A"],{"timestamps":[str(A.time.values[0])]})
    b=("B","raster_task.nonnegative",["exact"],{})
    y=run(c,graph(a,s,b)).data.dataset
    np.testing.assert_allclose(y[VAR],np.maximum(A[VAR].values[0],0),atol=1e-8,rtol=0)
    edit=d.copy(deep=True);edit[VAR].values[0,2,2]+=1.5
    z=run(replace_source(c,edit),graph(a,s,b)).data.dataset
    delta=(z[VAR]-y[VAR]).values
    assert np.argwhere(abs(delta)>1e-8).tolist()==[[2,2]] and delta[2,2]==pytest.approx(.20)
    np.testing.assert_array_equal(np.asarray(y.time_bounds).reshape(-1),A.time_bounds.values[0])
    with pytest.raises(ValueError):
        run(replace(c,model_constraints={"unit":"ug/m3","nonnegative":False}),graph(a,s,b))
    netcdf(y,VAR)
    log(case=17,actual_physical_pm25_nonnegative=True,A_only_B_ug_per_m3=.2,netcdf=True)


@pytest.mark.parametrize("i",[25,81])
def test_native_nearest_and_exact_real_labels(i):
    raw=genuine_spatial_bounds(physical_grid("2025-03-05T04",7,instantaneous=True))
    raw.time.attrs.update(time_basis="UTC",timezone="UTC")
    raw[VAR].attrs["spatial_semantics"]="cell_mean"
    t=raw.time.values
    want=t[[1,2,4]]+np.timedelta64(18,"m")
    c=replace(ctx(raw),parameters={"raster_target_times":list(map(str,want))})
    if i==25:
        pre=("actual_raw","bridge.select_time",["source:0"],{"timestamps":list(map(str,t[[0,1,2,4,5,6]]))})
        a=("A","temporal.raster_nearest",["actual_raw"],{})
        b=("B","bridge.select_time",["A"],{"timestamps":[str(want[1])]})
        plan=graph(pre,a,b)
        base=raw.copy(deep=True);base[VAR].values[2,2,2]+=1.11;base[VAR].values[3]+=87.
        day=2;delta=1.11
    else:
        raw[VAR].values[2,2,2]=np.nan
        c=replace_source(c,raw)
        a=("A","baseline.temporal_ffill",["source:0"],{})
        b=("B","temporal.raster_nearest",["A"],{})
        plan=graph(a,b)
        base=raw.copy(deep=True);base[VAR].values[1,2,2]+=1.11;base[VAR].values[3]+=87.
        day=1;delta=1.11
    y=run(c,plan).data.dataset
    z=run(replace_source(c,base),plan).data.dataset
    actual=(z[VAR]-y[VAR]).values
    assert actual[(0 if i==25 else 1),2,2]==pytest.approx(delta)
    if i==25:
        np.testing.assert_array_equal(y.time,want[[1]])
        wrong=(b[0],b[1],b[2],{"timestamps":[str(t[day])]})
        with pytest.raises(ValueError):
            run(c,graph(pre,a,wrong))
    else:
        np.testing.assert_array_equal(y.time,want)
        assert y.native_ffill_input_recovered_cells.sum().item()==1 and "recovery_mask" not in y[VAR].attrs
        with pytest.raises(ValueError):
            run(replace(c,parameters={"raster_target_times":[str(t[-1]+np.timedelta64(1,"m"))]}),plan)
    netcdf(y,VAR)
    log(case=i,A_actual_native_donor_only_K=delta,real_UTC_attested=True,netcdf=True)


def test_033_real_interior_grid_nearest_then_actual_affine_unit_change():
    d=genuine_spatial_bounds(physical_grid("2025-02-21T00",5))
    d[VAR].attrs.update(spatial_semantics="grid_estimate")
    d[VAR].values[2,2,2]=np.nan
    c=replace(ctx(d),parameters={"grid_gap_recovery":True},model_constraints={"unit":"K","output_unit":"degC"})
    a=("A","reconstruction.grid_gap_nearest",["source:0"],{"grid_gap_recovery":True})
    b=("B","units.harmonize",["A"],{"target_unit":"degC"})
    A=run(ctx(d),graph(a)).data.dataset
    y=run(c,graph(a,b)).data.dataset
    np.testing.assert_allclose(y[VAR],A[VAR]-273.15,atol=1.e-9,rtol=0)
    edit=d.copy(deep=True)
    for j,k in ((1,2),(3,2),(2,1),(2,3)):
        edit[VAR].values[2,j,k]+=.54
    z=run(replace_source(c,edit),graph(a,b)).data.dataset
    assert float((z[VAR]-y[VAR]).values[2,2,2])==pytest.approx(.54)
    np.testing.assert_array_equal(y.time_bounds,d.time_bounds)
    netcdf(y,VAR)
    log(case=33,A_actual_grid_fill_donor_only_degC=.54,has_true_UTC_bounds=True,netcdf=True)


def test_065_native_same_utc_gp_then_true_new_raster_linear_not_conditional_sigma():
    c,d,obs=_native_gp_frames()
    d=genuine_spatial_bounds(d)
    picked=d.time.values[[1,2,3]]+np.timedelta64(30,"m")
    c=replace(c,sources=(EcoDataBundle(d),),parameters={**c.parameters,"target_grid":d[["lat_bounds","lon_bounds"]],
                       "raster_target_times":list(map(str,picked))})
    a=("A","fusion.gp_residual",["source:0"],{})
    b=("B","temporal.raster_linear",["A"],{})
    A=run(c,graph(a)).data.dataset
    y=run(c,graph(a,b)).data.dataset
    np.testing.assert_allclose(y[VAR],A[VAR].interp(time=picked),atol=1.e-10,rtol=0)
    assert "residual_gp_std" not in y and "uncertainty_variable" not in y[VAR].attrs
    edit=obs.copy(deep=True);edit.loc[13,"value"]+=.63
    z=run(replace(c,observations=edit),graph(a,b)).data.dataset
    dif=float(abs(z[VAR]-y[VAR]).max());assert dif>.02
    wrong=replace(c,parameters={**c.parameters,"raster_target_times":[str(d.time.values[-1]+np.timedelta64(1,"m"))]})
    with pytest.raises(ValueError):
        run(wrong,graph(a,b))
    netcdf(y,VAR)
    log(case=65,A_independent_station_only_K=dif,native_same_UTC_not_moved=True,no_conditional_GP_sigma=True,netcdf=True)
