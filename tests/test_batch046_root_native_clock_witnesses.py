"""B46: real platform operators on finite controlled physically typed inputs."""
from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_batch021_history_output_directions import graph, netcdf, run
from test_batch027_affine_and_eqm_physical_routes import physical_grid, VAR
from test_batch035_median_gp_quality_time import ctx, _native_gp_frames
from test_batch041_root_verified_calendar_and_nearest import genuine_spatial_bounds
from test_batch043_verified_finite_operation_noops import (
    test_true_station_cohort_completed_grid_has_no_second_result as _check_single_supported_fit,
)
from test_batch045_recovered_native_surface_edk import fixture as edk_fixture

GP = "fusion.gp_residual"
EDK = "fusion.kriging_edk"
PM = "mass_concentration_of_pm2p5_ambient_aerosol_in_air"


def note(**payload):
    print(json.dumps(payload, sort_keys=True), flush=True)


def source(c, d):
    return replace(c, sources=(EcoDataBundle(d), *c.sources[1:]))


def at(c, times):
    return replace(c, parameters={**c.parameters, "raster_target_times": list(map(str, times))})


def actual(d, *nodes):
    return run(d, graph(*nodes)).data.dataset


def test_001_live_measured_universal_single_output_no_second_linear_clock():
    _check_single_supported_fit("station.pykrige_universal", "temporal.raster_linear", True)
    d = genuine_spatial_bounds(physical_grid("2025-08-14T16", 6, instantaneous=True))
    want = d.time.values[[1, 2, 3]] + np.timedelta64(30, "m")
    b = ("B", "temporal.raster_linear", ["source:0"], {})
    y = actual(at(ctx(d), want), b)
    np.testing.assert_allclose(y[VAR], d[VAR].interp(time=want), atol=1e-10, rtol=0)
    note(case=1, measured_A_effect_K=1.48, exact_live_skip=True, B_executed=False,
         independent_multi_epoch_B_positive=True)


def test_005_enclosed_native_cubic_hole_then_semantic_true_bounded_hour_group():
    d = genuine_spatial_bounds(physical_grid("2025-09-08T00", 6))
    d[VAR].attrs.update(spatial_semantics="grid_estimate", temporal_semantics="interval_mean")
    d.time.attrs.update(time_basis="UTC", timezone="UTC")
    d[VAR].values[1, 2, 2] = np.nan
    c = replace(ctx(d), parameters={"grid_gap_recovery": True}, model_constraints={"unit": "K"})
    a = ("A", "reconstruction.grid_gap_cubic", ["source:0"], {"grid_gap_recovery": True})
    b = ("B", "temporal.semantic_resample", ["A"], {"target_time_frequency": "3h"})
    cube = actual(c, a)
    mask = np.isfinite(d[VAR].values)
    np.testing.assert_array_equal(cube[VAR].values[mask], d[VAR].values[mask])
    assert np.isfinite(cube[VAR]).all()
    y = actual(c, a, b)
    np.testing.assert_allclose(y[VAR], cube[VAR].values.reshape(2, 3, *cube[VAR].shape[1:]).mean(axis=1),
                               atol=1e-8, rtol=0)
    want = d.time_bounds.values[[0, 3], 0]
    np.testing.assert_array_equal(y.time_bounds, np.column_stack((want, want+np.timedelta64(3, "h"))))
    changed = d.copy(deep=True)
    changed[VAR].values[1, :, :] += .72
    newer = actual(source(c, changed), a, b)
    diff = float((newer[VAR] - y[VAR]).values[0, 2, 2])
    assert diff == pytest.approx(.24, abs=2e-6)
    with pytest.raises(ValueError):
        actual(source(c, d.isel(time=[0, 1, 3, 4, 5])), a, b)
    netcdf(y, VAR)
    note(case=5, A_native_isolated_cubic_impute=True, B_actual_group_contributors=3,
         A_only_filled_cell_B_diff_K=diff, output_period_hours=3, netcdf=True)


def test_017_live_edk_same_actual_scalar_earlier_epoch_only_is_noop():
    c, _, stations, repair, edk = edk_fixture("cubic")
    q = actual(c, repair, edk)
    edit = stations.copy(deep=True)
    edit.loc[5, "value"] += .64
    newer = actual(replace(c, observations=edit), repair, edk)
    diff = float(abs(newer[VAR] - q[VAR]).max())
    assert diff > .20 and q.time.ndim == 0
    native = q.time.values
    b = ("B", "temporal.raster_nearest", [edk[0]], {})
    with pytest.raises(DAGError) as e:
        actual(at(c, [native]), repair, edk, b)
    assert e.value.details["kind"] == "no_new_information"
    assert e.value.trace[-1]["executed"] is False
    for wrong in ([native + np.timedelta64(29, "m")], [native, native], [str(native)+"+08:00"]):
        with pytest.raises(DAGError, match="Timed"):
            actual(at(c, wrong), repair, edk, b)
    saved_b = (b[0], b[1], ["source:0"], {})
    with pytest.raises(DAGError, match="Timed"):
        actual(at(source(c, q), [native]), saved_b)
    netcdf(q, VAR)
    note(case=17, true_live_edk_model_and_measured_requirements=True, A_station_only_K=diff,
         native_clock=str(native), B_executed=False, preserved_A_netcdf=True)


def test_029_actual_independent_native_gp_samples_then_xclim_period_state():
    c, d, obs = _native_gp_frames()
    # Six independent same-phase snapshots, not daily interval means.
    extra = d.isel(time=[-1]).assign_coords(time=[d.time.values[-1]+np.timedelta64(1, "h")])
    import xarray as xr
    ds = xr.concat((d, extra), "time")
    time = pd.date_range("2025-06-01T13:00", periods=6, freq="D")
    ds = genuine_spatial_bounds(ds.assign_coords(time=time))
    ds.time.attrs.update(time_basis="UTC", timezone="UTC")
    ds[VAR].attrs["physical_definition"] = "independently available instantaneous air temperature sampled at 13:00 UTC daily"
    sixth = obs.iloc[-6:].copy(deep=True)
    sched = pd.concat([obs, sixth], ignore_index=True)
    sched.attrs.update(obs.attrs)
    sched["time"] = time.repeat(6)
    # Fixed independent synthetic sensor field. No observational values are rebuilt
    # from the model data during either causal run.
    weekday = np.repeat(np.arange(6), 6)
    order = np.tile(np.arange(6), 6)
    sched["value"] = (280.4 + .048*weekday + .65*np.cos(.38*weekday)
                      + .39*(sched.latitude-30.) + .93*(sched.longitude-110.)
                      + .083*np.sin(1.71*order + .51*weekday))
    c = replace(source(c, ds), observations=sched, parameters={**c.parameters,
        "target_grid": ds[["lat_bounds", "lon_bounds"]]})
    a = ("A", GP, ["source:0"], {})
    b = ("B", "temporal.xclim_statistics", ["A"], {"statistic": "mean", "target_frequency": "3D",
                                                   "temporal_semantics": "state"})
    q = actual(c, a)
    y = actual(c, a, b)
    np.testing.assert_array_equal(q.time, time.values)
    np.testing.assert_allclose(y[VAR], q[VAR].values.reshape(2, 3, *q[VAR].shape[1:]).mean(axis=1),
                               rtol=0, atol=1e-8)
    assert "time_bounds" not in y and "residual_gp_std" not in y
    assert "uncertainty_variable" not in y[VAR].attrs
    np.testing.assert_array_equal(y.daily_state_sample_utc, time.values)
    assert y.contributing_sample_count.sizes["time"]==2
    assert bool((y.contributing_sample_count==3).all())
    edit = sched.copy(deep=True)
    edit.loc[5, "value"] += .74
    want = abs(actual(replace(c, observations=edit), a, b)[VAR] - y[VAR])
    np.testing.assert_array_equal(want.values[1], 0)
    diff = float(want.values[0].max())
    assert diff > .02
    bad = (b[0], b[1], b[2], {**b[3], "temporal_semantics": "interval_mean"})
    with pytest.raises(ValueError,match="interval means/totals"):
        actual(c, a, bad)
    four_days=source(c,ds.isel(time=slice(0,4)))
    four_days=replace(four_days,observations=sched.iloc[:24].copy())
    with pytest.raises(ValueError,match="full groups"):
        actual(four_days,a,b)
    netcdf(y, VAR)
    note(case=29, independent_actual_GP_station_only_K=diff, days_per_group=3, real_UTC_phase="13:00",
         no_claim_of_continuous_day_or_gp_sigma=True, netcdf=True)


def pm_native(*, instantaneous):
    d = genuine_spatial_bounds(physical_grid("2025-09-08T00", 6, instantaneous=instantaneous))
    d[VAR].attrs.update(units="ug/m3", physical_variable=PM, spatial_semantics="grid_estimate",
                       physical_definition="native model PM2.5 mass concentration")
    d.attrs.update(source_role="model_estimate", time_basis="UTC")
    d.time.attrs.update(time_basis="UTC", timezone="UTC")
    d[VAR].values[:] = 12.1 + .41*np.arange(6)[:, None, None]
    d[VAR].values[2, 2, 2] = -.68
    c = replace(ctx(d), target_lat=tuple(d.lat.values), target_lon=tuple(d.lon.values),
                model_constraints={"unit":"ug/m3","nonnegative":True})
    return d, c


def test_041_exact_native_period_selected_by_nearest_then_nonnegative_projection():
    d, c = pm_native(instantaneous=False)
    t = d.time.values
    c = at(c, t[[2]])
    a = ("A", "temporal.raster_nearest", ["source:0"], {})
    b = ("B", "raster_task.nonnegative", ["A"], {})
    y = actual(c, a, b)
    original = actual(replace(c, model_constraints={"unit":"ug/m3"}), a)
    np.testing.assert_array_equal(original.time_bounds, d.time_bounds.values[[2]])
    np.testing.assert_allclose(y[VAR], np.maximum(d[VAR].values[2], 0), atol=1e-10, rtol=0)
    np.testing.assert_array_equal(np.asarray(y.time_bounds).reshape(-1), d.time_bounds.values[2])
    q = d.copy(deep=True)
    q[VAR].values[2, 2, 2] = .77
    q[VAR].values[4] += 90.
    z = actual(source(c, q), a, b)
    diff = z[VAR].values-y[VAR].values
    assert np.argwhere(abs(diff)>1e-9).tolist() == [[2, 2]] and diff[2,2] == pytest.approx(.77)
    with pytest.raises(ValueError):
        actual(at(c, [t[2]+np.timedelta64(1, "m")]), a, b)
    with pytest.raises(ValueError):
        actual(replace(c, model_constraints={"unit":"ug/m3","nonnegative":False}), a, b)
    netcdf(y, VAR)
    note(case=41, exact_chosen_native_interval=True, unauthorized_clip_blocked=True,
         A_donor_only_B_new_ug_per_m3=.77, netcdf=True)


def test_057_native_pm_constraint_then_distinct_nearest_queries_no_outside_support():
    d, c = pm_native(instantaneous=True)
    d[VAR].values[0, 3, 3] = -.29  # Projection still actually modifies values in both runs.
    t = d.time.values
    targets = t[[1, 2, 3]]+np.timedelta64(17, "m")
    c = at(c, targets)
    a = ("A", "constraint.series_nonnegative", ["source:0"], {})
    b = ("B", "temporal.raster_nearest", ["A"], {})
    y = actual(c, a, b)
    np.testing.assert_array_equal(y.time, targets)
    np.testing.assert_array_equal(y.raster_nearest_original_utc_donor, t[[1,2,3]])
    np.testing.assert_array_equal(y[VAR], np.maximum(d[VAR].values[[1,2,3]], 0))
    q = d.copy(deep=True)
    q[VAR].values[2, 2, 2] = .84
    q[VAR].values[-1] += 98.
    z = actual(source(c, q), a, b)
    diff = z[VAR].values-y[VAR].values
    assert np.argwhere(abs(diff)>1e-9).tolist() == [[1, 2, 2]] and diff[1,2,2] == pytest.approx(.84)
    with pytest.raises(ValueError):
        actual(at(c, [*targets, t[-1]+np.timedelta64(1, "m")]), a, b)
    with pytest.raises(ValueError,match="tied donors"):
        actual(at(c, t[[2]]+np.timedelta64(30,"m")), a, b)
    with pytest.raises(ValueError,match="No new projected"):
        actual(at(c, [t[2]]), a, b)
    untrusted=d.copy(deep=True)
    untrusted[VAR].attrs["source_role"]="measured"
    with pytest.raises(ValueError,match="native model values"):
        actual(source(c,untrusted),a,b)
    with pytest.raises(DAGError) as same:
        actual(at(c,t),a,b)
    assert same.value.details["kind"]=="no_new_information" and same.value.trace[-1]["executed"] is False
    netcdf(y, VAR)
    note(case=57, true_new_bracketed_UTC_targets=True, explicit_native_pm_zero_bound=True,
         A_native_donor_only_B_ug_per_m3=.84, netcdf=True)
