"""C13 actual native-time positives, complementary fills, and independent same-purpose controls."""
from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.station_series import station_target_from_dataset
from ecodata.core.schemas import EcoDataBundle
from ecodata.algorithms.dag import DAGError
from test_batch009_station_affine_history import VAR
from test_batch010_station_ratio_and_daily_scaling import daily_scaling_context
from test_batch011_unit_affine_daily_dqm import dqm_fixture
from test_batch021_history_output_directions import graph,netcdf,run
from test_remediation003_train_temporal import shift_time
from test_remediation50_cycle008_honest_points import _native_station_background,_safe_sealed,_true_grid,step

DQM="bias.xsdba_dqm"
EQM="bias.xsdba_eqm"
NEAR="reconstruction.daily_nearest"
FALLBACK="fusion.series_missing_fallback"
RATIO="bias.prior_series_ratio"
MONTH="bias.prior_series_monthly_ratio"
POINTS="bridge.grid_to_points"
FUSED="fusion.station_grid_affine"


def data(alt,*,complete=False):
    app,old,ref,held=dqm_fixture()
    if alt:
        old,ref=(shift_time(d,np.timedelta64(-366,"D")) for d in (old,ref))
        app,held=(shift_time(d,np.timedelta64(47,"D")) for d in (app,held))
    t=np.arange(len(old.time))
    old[VAR].values[:,0,0]=12.+3*np.sin(t*.13)+.8*np.cos(t*.037)+.013*t
    if alt:
        ref[VAR].values[:,0,0]+=.24+.13*np.cos(.29*t)
    if complete:
        app[VAR].values[:,0,0]=12.2+.35*np.cos(np.arange(len(app.time))*.71)+.08*np.arange(len(app.time))
    assert old.attrs["source_id"]==app.attrs["source_id"]!=ref.attrs["source_id"]
    assert np.array_equal(old.time_bounds,ref.time_bounds)
    assert old.time_bounds.values[-1,1]<app.time_bounds.values[0,0]
    assert np.isfinite(old[VAR]).all() and np.isfinite(ref[VAR]).all()
    return app,old,ref,held


def ctx(app,old,ref,**kwargs):
    return replace(daily_scaling_context(app,old,ref),parameters=dict(
       training_reference=ref[VAR].assign_attrs(split="train"),
       historical_simulation=old[VAR].assign_attrs(split="train"),
       verified_station_target=station_target_from_dataset(ref,VAR),
       calibration_source_id=app.attrs["source_id"],nquantiles=10,**kwargs))


def lock(folder,held):
    tmp=folder/"held-original.nc"
    for k in ("time","time_bounds"):
        held[k].encoding["units"]="days since 2000-01-01"
    held.to_netcdf(tmp)
    return lambda:sha256(tmp.read_bytes()).hexdigest()


@pytest.mark.parametrize("alt",[False,True])
def test_C13_dqm_native_point_same_real_utc_nearest_not_manufactured_gap(tmp_path,alt):
    app,old,ref,hold=data(alt)
    checked=lock(tmp_path,hold);signature=checked()
    c=ctx(app,old,ref)
    a=step("A",DQM,["source:0"])
    b=step("B",NEAR,["A"],{"max_gap_days":1})
    altered=run(c,graph(a)).data.dataset
    result=run(c,graph(a,b))
    final=result.data.dataset
    holes=np.flatnonzero(~np.isfinite(app[VAR].values[:,0,0]))
    assert holes.tolist()==[3,35]
    np.testing.assert_array_equal(np.flatnonzero(~np.isfinite(altered[VAR].values[:,0,0])),holes)
    np.testing.assert_array_equal(np.flatnonzero(final[VAR+"__recovered"].values[:,0,0]),holes)
    assert np.isfinite(final[VAR]).all()
    # With isolated missing dates, two real retained neighboring days tie;
    # the existing nearest kernel chooses the earlier actual donor.
    just=altered[VAR].values[:,0,0].copy()
    just[holes]=just[holes-1]
    np.testing.assert_allclose(final[VAR].values[:,0,0],just,rtol=0,atol=1.e-12)
    previous=ref.copy(deep=True)
    previous[VAR].values[:,0,0]+=.82+.21*np.cos(.29*np.arange(len(old.time)))
    a_only=run(ctx(app,old,previous),graph(a,b)).data.dataset
    control=run(c,graph(step("B",NEAR,["source:0"],{"max_gap_days":1}))).data.dataset
    effect=float(abs(final[VAR].values[holes]-a_only[VAR].values[holes]).max())
    bypass=float(abs(final[VAR].values[holes]-control[VAR].values[holes]).max())
    assert min(effect,bypass)>.15
    np.testing.assert_array_equal(final.time_bounds,app.time_bounds)
    netcdf(final,VAR)
    mixed_site=replace(c,parameters={**c.parameters,"verified_station_target":{**c.parameters["verified_station_target"],
                              "lat":float(app.lat.item())+.037}})
    with pytest.raises(ValueError,match="station|location|coordinate|site"):
        run(mixed_site,graph(a,b))
    filled=app.assign({VAR:app[VAR].interpolate_na("time")})
    with pytest.raises(DAGError,match="没有缺口.*不执行重复补缺") as no_information:
        run(ctx(filled,old,ref),graph(a,b))
    assert no_information.value.details.get("kind")=="no_new_information"
    assert checked()==signature
    print("REM50C13 "+json.dumps(dict(original_id="12-051",alt=alt,A_fit_only_new_B_values=effect,
          actual_B_bypass=bypass,true_current_original_holes=2,day_bounds=True,actual_earlier_measured_days=len(old.time),
          B_has_no_second_fit=True,complete_input_typed_noop=True,original_lock_unchanged=True,NC=True,registered=True)))


@pytest.mark.parametrize("alt",[False,True])
def test_C13_DQM_fallback_keeps_A_values_without_A_effect_on_B_new_days(tmp_path,alt):
    app,old,ref,hold=data(alt)
    checked=lock(tmp_path,hold);before=checked()
    donor=app.copy(deep=True).assign_attrs(source_id="independent-native-real-current-donor")
    donor[VAR].values[:,0,0]=11.3+.61*np.sin(.34*np.arange(len(donor.time)))
    c=ctx(app,old,ref)
    c=replace(c,sources=(c.sources[0],EcoDataBundle(donor)))
    a=step("A",DQM,["source:0"]);b=step("B",FALLBACK,["A","source:1"],{"primary_index":0})
    holes=[3,35]
    z=run(c,graph(a,b)).data.dataset
    a_only=ref.copy(deep=True);a_only[VAR].values[:,0,0]+=.78+.18*np.sin(.21*np.arange(len(ref.time)))
    x=run(replace(c,parameters=ctx(app,old,a_only).parameters),graph(a,b)).data.dataset
    donor_only=donor.copy(deep=True);donor_only[VAR].values[holes,0,0]+=.89
    y=run(replace(c,sources=(c.sources[0],EcoDataBundle(donor_only))),graph(a,b)).data.dataset
    bare=run(c,graph(step("B",FALLBACK,["source:0","source:1"],{"primary_index":0}))).data.dataset
    np.testing.assert_array_equal(z[VAR].values[holes],x[VAR].values[holes])
    np.testing.assert_array_equal(z[VAR].values[holes],bare[VAR].values[holes])
    np.testing.assert_allclose((y[VAR]-z[VAR]).values[holes],.89,rtol=0,atol=1.e-12)
    assert float(abs(x[VAR]-z[VAR]).max())>.25 and np.isfinite(z[VAR]).all()
    with pytest.raises(ValueError,match="UTC|unit|incompatible"):
        d=donor.copy(deep=True)
        d[VAR].attrs["units"]="K"
        run(replace(c,sources=(c.sources[0],EcoDataBundle(d))),graph(a,b))
    assert checked()==before
    netcdf(z,VAR)
    print("REM50C13 "+json.dumps(dict(original_id="12-088",alt=alt,A_fit_only_retained=float(abs(x[VAR]-z[VAR]).max()),
         A_fit_on_B_new_gaps=0.,independent_B_actual_donor_change=.89,same_gap_values_without_A=True,
         actual_older_distinct_measurements=True,NC=True,registered=True)))


@pytest.mark.parametrize("case,method",[("12-034",EQM),("12-069",DQM)])
@pytest.mark.parametrize("alt",[False,True])
def test_C13_independent_alternative_bias_fits_same_target_not_a_stack(tmp_path,case,method,alt):
    app,earlier,ref,held=data(alt,complete=True)
    before=lock(tmp_path,held);signature=before()
    a=step("A",method,["source:0"]);b=step("B",RATIO,["source:0"])
    other_raw=shift_time(earlier,np.timedelta64(-812,"D"))
    other_obs=shift_time(ref,np.timedelta64(-812,"D")).assign_attrs(source_id="independent_second_earlier_same_point_gauge")
    assert other_raw.time_bounds.values[-1,1]<earlier.time_bounds.values[0,0]
    other_obs[VAR].values[:,0,0]=.93+.123*np.sin(np.arange(len(other_raw.time))*.27)+1.14*other_raw[VAR].values[:,0,0]
    coefficient=float(other_obs[VAR].sum()/other_raw[VAR].sum())
    state=xr.Dataset({"mean_ratio":xr.DataArray(coefficient)},
        attrs=dict(unit="mm/day",calibration_source_id=app.attrs["source_id"],
             training_end=str(pd.Timestamp(other_raw.time.values[-1]))))
    # Use the independently recomputed B state on the same located original
    # model field, alongside (not after) A's older fitted transform.
    a_cfg=ctx(app,earlier,ref)
    b_cfg=replace(a_cfg,parameters={"fitted_state":state})
    x=run(a_cfg,graph(a)).data.dataset; y=run(b_cfg,graph(b)).data.dataset
    np.testing.assert_allclose(y[VAR],app[VAR]*coefficient,rtol=0,atol=1.e-11)
    delta=[float(abs(z[VAR]-app[VAR]).max()) for z in (x,y)]
    assert min(delta)>.2 and np.isfinite(x[VAR]).all() and np.isfinite(y[VAR]).all()
    combined=replace(a_cfg,parameters={**a_cfg.parameters,"fitted_state":state})
    sink=step("B",RATIO,["A"])
    with pytest.raises(ValueError,match="second bias correction|Already calibrated"):
        run(combined,graph(a,sink))
    with pytest.raises(ValueError,match="second bias correction|Already calibrated"):
        run(combined,graph(a,step("legal-unit","units.harmonize",["A"],{"target_unit":"cm/day"}),
                          step("B",RATIO,["legal-unit"])))
    detached=_safe_sealed(x,VAR)
    with pytest.raises(ValueError,match="second bias correction|Already calibrated"):
        run(replace(b_cfg,sources=(EcoDataBundle(detached),)),graph(b))
    netcdf(y,VAR)
    assert before()==signature
    print("REM50C13 "+json.dumps(dict(original_id=case,alt=alt,A_standalone_numeric=delta[0],B_standalone_numeric=delta[1],
          independent_true_earlier_samples=730,actual_same_station_and_estimand=True,
          repeat_direct_unit_and_detached_refused=True,original_lock_unchanged=True,NC=True,registered=True)))


@pytest.mark.parametrize("alt",[False,True])
def test_C13_monthly_real_twelve_months_one_site_never_new_grid_to_points(alt):
    app,earlier,ref,held=data(alt,complete=True)
    old=earlier[VAR].values[:,0,0]; obs=ref[VAR].values[:,0,0]
    month=earlier.time.dt.month.values
    ratios=[float(obs[month==i].sum()/old[month==i].sum()) for i in range(1,13)]
    state=xr.Dataset({"monthly_ratio":("month",ratios)},coords={"month":np.arange(1,13)},attrs=dict(
      training_end=str(pd.Timestamp(earlier.time.values[-1])),calibration_source_id=app.attrs["source_id"]))
    c=replace(ctx(app,earlier,ref),parameters={"fitted_state":state})
    a=step("A",MONTH,["source:0"])
    forecast=run(c,graph(a)).data.dataset
    delta=float(abs(forecast[VAR]-app[VAR]).max())
    assert delta>.2 and forecast[VAR].shape[1:]==(1,1)
    netcdf(forecast,VAR)
    grid=_true_grid(VAR,app.time,app.time_bounds,int(alt))
    q=xr.Dataset(coords=dict(point=[0,1],lat=("point",grid.lat.values[[1,3]]+.08),
             lon=("point",grid.lon.values[[1,3]]+.08)),attrs=dict(crs="EPSG:4326",source_id="two-survey-query-sites"))
    pp=step("B",POINTS,["source:0","source:1"],{"method":"linear"})
    b_cfg=replace(c,sources=(EcoDataBundle(grid),EcoDataBundle(q)))
    sampled=run(b_cfg,graph(pp)).data.dataset
    expected=grid[VAR].interp(lat=q.lat,lon=q.lon)
    np.testing.assert_allclose(sampled[VAR],expected,rtol=0,atol=1.e-9)
    shifted=grid.copy(deep=True);shifted[VAR].values[:]+=.91
    other=run(replace(b_cfg,sources=(EcoDataBundle(shifted),EcoDataBundle(q))),graph(pp)).data.dataset
    np.testing.assert_allclose(other[VAR]-sampled[VAR],.91,rtol=0,atol=1.e-9)
    netcdf(sampled,VAR)
    combined=replace(c,sources=(c.sources[0],EcoDataBundle(q)))
    guard="single located station|not a raster|lat and lon dimensions|lat/lon"
    with pytest.raises(ValueError,match=guard):
        run(combined,graph(a,step("B",POINTS,["A","source:1"],{"method":"linear"})))
    with pytest.raises(ValueError,match=guard):
        run(replace(c,sources=(EcoDataBundle(_safe_sealed(forecast,VAR)),EcoDataBundle(q))),graph(pp))
    print("REM50C13 "+json.dumps(dict(original_id="12-072",alt=alt,A_real_twelve_months_single_site_change=delta,
          B_real_2D_native_control_own_perturbation=.91,no_spatial_support_in_A=True,
          direct_and_detached_rejected=True,NC=True,registered=True)))


@pytest.mark.parametrize("alt",[False,True])
def test_C13_measured_plus_point_estimate_cannot_become_DQM_raw_model(tmp_path,alt):
    site,app,original_grid,station_ref=_native_station_background(tmp_path/"prior-affine-station",FUSED,alt)
    a=step("A",FUSED,["source:0","source:1"])
    result=run(site,graph(a)).data.dataset
    own=app[site.variable].values
    good=np.isfinite(own)
    assert (~good).sum()==3
    np.testing.assert_array_equal(result[site.variable].values[good],own[good])
    assert np.isfinite(result[site.variable]).all()
    netcdf(result,site.variable)
    # Separate credible alternate: an independently generated original
    # co-located physical point forecast, mature early forecast and gauge.
    b_live,b_old,b_ref,b_hold=data(alt,complete=True)
    b_live,b_old,b_ref=(p.assign_coords(lat=app.lat,lon=app.lon) for p in (b_live,b_old,b_ref))
    assert b_live[VAR].attrs["physical_variable"]==app[site.variable].attrs["physical_variable"]
    assert b_live[VAR].attrs["units"]==app[site.variable].attrs["units"]
    b=step("B",DQM,["source:0"])
    config=ctx(b_live,b_old,b_ref)
    alternative=run(config,graph(b)).data.dataset
    effect=float(abs(alternative[VAR]-b_live[VAR]).max())
    assert effect>.2
    netcdf(alternative,VAR)
    combined=replace(site,parameters={**site.parameters,**{k:v for k,v in config.parameters.items()
                                           if k!="verified_station_target"}})
    with pytest.raises(ValueError,match="second bias correction|calibrated distribution"):
        run(combined,graph(a,step("B",DQM,["A"])))
    persisted=_safe_sealed(result,site.variable)
    if site.variable!=VAR:
        persisted=persisted.rename({site.variable:VAR})
    with pytest.raises(ValueError,match="second bias correction|calibrated distribution"):
        run(replace(config,sources=(EcoDataBundle(persisted),)),graph(b))
    print("REM50C13 "+json.dumps(dict(original_id="12-089",alt=alt,A_distinct_only_actual_station_gaps=3,
           actual_measured_values_preserved=True,B_real_original_model_same_support_alternative=effect,
           no_recalibration_of_mixed_measured_station=True,NC=True,registered=True)))
