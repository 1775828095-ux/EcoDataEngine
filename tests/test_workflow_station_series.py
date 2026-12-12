"""Executable station-series case-by-case checks (original audit numbering)."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.resource_preparation import prepare
from ecodata.algorithms.station_series import StationSeriesBridge, station_target_from_dataset
from ecodata.core.schemas import EcoDataBundle

VAR = "field"
PAST = "2023-01-01"
PRESENT = "2025-03-01"
ENTITY = "S-15"
LOCATION = (30.4, 110.4)
LAT = np.arange(30., 31.01, .2)
LON = np.arange(110., 111.01, .2)


def dataset(clock, periods, *, daily=False, unit=None, station=False, measured=False,
            earliest=PRESENT, split=None, period_bounds=True, missing=(), wholly_finite=False):
    time = pd.date_range(earliest, periods=periods, freq=clock)
    unit = unit or ("mm/day" if daily else "K")
    lat, lon = ([LOCATION[0]], [LOCATION[1]]) if station else (LAT, LON)
    values = (np.arange(periods, dtype=float)[:, None, None] * .13 + np.asarray(lat)[None, :, None] * .33
              + np.asarray(lon)[None, None, :] * .14 + (270 if not daily else 0))
    if not wholly_finite:
        values[list(missing)] = np.nan
    physical = "precipitation_amount" if daily else "air_temperature"
    data = xr.Dataset({VAR: (("time", "lat", "lon"), values, dict(
        units=unit, physical_variable=physical, time_basis="UTC", data_kind="continuous",
        temporal_semantics="accumulation" if daily else "instantaneous",
        spatial_semantics="point" if station else "grid_estimate"))},
        coords=dict(time=time, lat=lat, lon=lon),
        attrs=dict(source_id="station_history" if measured else "model_input", time_basis="UTC", crs="EPSG:4326",
                   **(dict(entity_id=ENTITY) if station else {}),
                   **(dict(source_role="measured") if measured else {})))
    if split:
        data.attrs["split"] = split
        data[VAR].attrs["split"] = split
    if daily and period_bounds:
        data["time_bounds"] = (("time", "bounds"), np.stack((time.values, (time + pd.Timedelta(days=1)).values), axis=1))
        data.time.attrs["bounds"] = "time_bounds"
    return data


def location():
    return station_target_from_dataset(dataset("h", 2, station=True, measured=True), VAR)


def algorithm_context(ds, *, history=None, with_target=True, **options):
    params = dict(options)
    if with_target:
        params["verified_station_target"] = location()
    if history is not None:
        params.update(allow_training=True, prior_resources={"training_reference": history})
    return AlgorithmContext((EcoDataBundle(ds),), VAR, "continuous", target_lat=tuple(LAT[1:-1]),
                            target_lon=tuple(LON[1:-1]), parameters=params, model_constraints={"nonnegative": True})


def graph(a, b, *, options=None, station_series=None):
    nodes = [dict(id="upstream", algorithm=a, parents=["source:0"], parameters=options or {})]
    parent = "upstream"
    if station_series:
        nodes.append(dict(id="extract", algorithm="bridge.station_series", parents=[parent], parameters=dict(
            series_kind=station_series)))
        parent = "extract"
    nodes.append(dict(id="downstream", algorithm=b, parents=[parent], parameters={}))
    return dict(nodes=nodes, output="downstream")


@pytest.mark.parametrize("audit,first,last,unit,options", [
    (4, "spatial.regrid.nearest", "reconstruction.daily_linear", "mm", {}),
    (13, "units.harmonize", "reconstruction.daily_nearest", "cm", {"target_unit": "mm"}),
])
def test_daily_ape_really_uses_the_upstream_field(audit, first, last, unit, options):
    a = dataset("D", 7, daily=True, missing=(2,), unit=unit)
    p = UnifiedAlgorithmPipeline(platform_registry())
    context = algorithm_context(a)
    if audit == 4:
        # The A-grid centre near this station samples a different original cell
        # from the direct station lookup; a shortcut that bypasses A fails.
        context = replace(context, target_lat=(30.11,30.62,30.91), target_lon=(110.11,110.62,110.91))
    result = p.run_graph(context, graph(first, last, options=options), allow_method_replanning=False)
    assert [node["algorithm"] for node in result.report["graph"]["nodes"]] == [first, "bridge.station_series", last]
    assert result.report["connection"]["planner"] == "APE"
    output = result.data.dataset
    assert output[VAR].dims == ("time", "lat", "lon")
    assert output[VAR].attrs["spatial_semantics"] == "point_estimate"
    assert output[VAR].attrs["units"] == "mm/day"
    assert output.time_bounds.equals(a.time_bounds)
    original = a[VAR].sel(lat=LOCATION[0], lon=LOCATION[1], method="nearest").values
    if audit == 4:
        regridded_parent = a[VAR].sel(lat=30.6, lon=110.6, method="nearest").values
        assert not np.allclose(original, regridded_parent, equal_nan=True)
        original = regridded_parent
    scale = 10 if audit == 13 else 1
    np.testing.assert_allclose(output[VAR].values[[0,1,3],0,0], original[[0,1,3]] * scale)
    assert np.isfinite(output[VAR].values[2,0,0])
    assert output[VAR+"__recovered"].values[:,0,0].tolist() == [0,0,1,0,0,0,0]
    with pytest.raises(ValueError) as blocked:
        p.run_graph(algorithm_context(a.drop_vars("time_bounds")), graph(first, last, options=options),
                    allow_method_replanning=False)
    assert "bounds" in str(blocked.value.details.get("connection_attempts"))


@pytest.mark.parametrize("audit,method,last,missing", [
    (3, "monthly_ratio", "reconstruction.daily_nearest", (2,)),
    (12, "ratio", "reconstruction.daily_ffill", (0, 3)),
    (15, "affine", "reconstruction.daily_nearest", ()),
])
def test_prior_matches_actual_station_before_daily_recovery(audit, method, last, missing):
    first = "bias.prior_series_"+method
    daily = dataset("D", 7, daily=True, station=True, missing=missing)
    prior_sim = dataset("D", 365, daily=True, station=True, earliest=PAST, split="train")
    prior_obs = dataset("D", 365, daily=True, station=True, measured=True, earliest=PAST, split="train")
    prior_obs[VAR].values[:] = prior_sim[VAR].values * 1.25
    parameters = dict(allow_training=True, prior_resources=dict(training_reference=prior_obs, historical_simulation=prior_sim))
    ctx = algorithm_context(daily, **parameters)
    ctx = prepare(ctx, parameters["prior_resources"], None, dict(task="temporal"), input_variable=VAR)
    p = UnifiedAlgorithmPipeline(platform_registry())
    if audit == 15:
        with pytest.raises(ValueError, match="没有缺口") as skipped:
            p.run_graph(ctx, graph(first, last), allow_method_replanning=False)
        assert skipped.value.details["kind"] == "no_new_information"
        assert skipped.value.trace[-1]["status"] == "SKIPPED_NO_NEW_INFORMATION"
        actual = p.run_graph(ctx, {"nodes": [
            dict(id="only", algorithm=first, parents=["source:0"], parameters={})], "output": "only"},
            allow_method_replanning=False)
        np.testing.assert_allclose(actual.data.dataset[VAR], daily[VAR] + float(ctx.parameters["fitted_state"].affine_intercept))
        return
    result = p.run_graph(ctx, graph(first, last), allow_method_replanning=False)
    assert [node["algorithm"] for node in result.report["graph"]["nodes"]] == [first, last]
    out = result.data.dataset
    assert out.attrs["entity_id"] == ENTITY
    assert out[VAR].attrs["spatial_semantics"] == "point"
    assert out.attrs["calibration_signature"] == "prior_series_"+method
    upstream = next(step for step in result.report["trace"] if step["operation"] == first)
    assert upstream["outputs"]["field"]["metadata"]["report"]["prior_entity"] == ENTITY
    assert out.time_bounds.equals(daily.time_bounds)
    if audit == 12:
        wrong_state = ctx.parameters["fitted_state"].assign_attrs(retained_entity_id="Wrong-15")
        bad = replace(ctx, parameters={**ctx.parameters, "fitted_state": wrong_state})
        with pytest.raises(ValueError, match="Prior coefficients"):
            p.run_graph(bad, graph(first, last), allow_method_replanning=False)
    original = daily[VAR].values[:,0,0]
    output = out[VAR].values[:,0,0]
    observed = np.isfinite(original)
    adjusted = (original + float(ctx.parameters["fitted_state"].affine_intercept)
                if method == "affine" else original * 1.25)
    np.testing.assert_allclose(output[observed], adjusted[observed])
    if audit == 12:
        assert np.isnan(output[0]) and output[3] == output[2]


def test_01_actual_quantile_adjustment_then_verified_station_estimate():
    p = UnifiedAlgorithmPipeline(platform_registry())
    a = dataset("D", 8, daily=True, missing=(2,), unit="mm")
    hist = dataset("D", 55, daily=True, earliest=PAST, split="train", unit="mm")
    ref = hist.copy(deep=True)
    ref[VAR].values += 2.1
    ctx = algorithm_context(a, training_reference=ref[VAR], historical_simulation=hist[VAR], nquantiles=5)
    result = p.run_graph(ctx, graph("bias.xsdba_eqm", "reconstruction.daily_linear"), allow_method_replanning=False)
    ds = result.data.dataset
    assert ds.attrs["bias_adjustment_applied"] == "bias.xsdba_eqm"
    assert ds[VAR].attrs["source_role"] == "model_estimate"
    assert ds[VAR].attrs["spatial_semantics"] == "point_estimate"
    np.testing.assert_allclose(ds[VAR].values[1,0,0],
        a[VAR].sel(lat=LOCATION[0], lon=LOCATION[1], method="nearest").values[1] + 2.1, atol=.005)
    assert np.isfinite(ds[VAR].values[2,0,0])


def test_14_immutable_areal_support_is_not_a_real_station():
    p = UnifiedAlgorithmPipeline(platform_registry())
    a = dataset("D", 7, daily=True, missing=(2,))
    a[VAR].attrs["spatial_semantics"] = "cell_mean"
    with pytest.raises(ValueError, match="conservative|conserv|area|spatial support"):
        p.run_graph(algorithm_context(a), graph("spatial.regrid.conservative", "reconstruction.daily_ffill"),
                    allow_method_replanning=False)


@pytest.mark.parametrize("audit,first,sink,missing", [
    (62, "spatial.regrid.nearest", "baseline.temporal_hour_median", (3,)),
    (63, "spatial.regrid.nearest", "baseline.temporal_calendar_knn", (3,)),
    (64, "spatial.nearest", "baseline.temporal_hour_median", (3,)),
    (65, "spatial.xarray_mean", "baseline.temporal_calendar_knn", (3,)),
    (67, "spatial.xarray_cubic", "baseline.temporal_calendar_knn", ()),
])
def test_hourly_grid_actual_path_with_matching_earlier_history(audit, first, sink, missing):
    p = UnifiedAlgorithmPipeline(platform_registry())
    a = dataset("h", 25, missing=missing)
    history = dataset("h", 72, earliest=PAST, station=True, measured=True, split="train")
    opts = {}
    ctx = algorithm_context(a, history=history)
    if audit == 65:
        # A is a true coarsening, not an identity mean.
        ctx = replace(ctx, target_lat=(LAT[1], LAT[4]), target_lon=(LON[1], LON[4]))
    if audit == 67:
        with pytest.raises(ValueError, match="没有缺口") as skipped:
            p.run_graph(ctx, graph(first, sink, options=opts), allow_method_replanning=False)
        assert skipped.value.details["kind"] == "no_new_information"
        assert skipped.value.trace[-1]["status"] == "SKIPPED_NO_NEW_INFORMATION"
        assert first in [step.get("operation") for step in skipped.value.trace]
        assert "bridge.station_series" in [step.get("operation") for step in skipped.value.trace]
        return
    result = p.run_graph(ctx, graph(first, sink, options=opts), allow_method_replanning=False)
    assert [node["algorithm"] for node in result.report["graph"]["nodes"]] == [first, "bridge.station_series", sink]
    out = result.data.dataset
    assert out[VAR].dims == ("time",)
    assert out[VAR].attrs["spatial_semantics"] == "point_estimate"
    assert out[VAR].attrs["source_role"] == "model_estimate"
    assert out.attrs["entity_id"] == ENTITY and np.isfinite(out[VAR]).all()
    assert float(out.lat) == LOCATION[0] and float(out.lon) == LOCATION[1]
    assert result.report["trace"][-1]["outputs"]["field"]["metadata"]["report"]["filled"] == len(missing)
    if audit in (62, 63, 64):
        expected = a[VAR].sel(lat=LOCATION[0], lon=LOCATION[1], method="nearest").values
        np.testing.assert_allclose(out[VAR].values[np.isfinite(expected)], expected[np.isfinite(expected)])
    if audit == 62:
        wrong = history.assign_attrs(entity_id="WRONG")
        with pytest.raises(ValueError, match="same station|history"):
            p.run_graph(algorithm_context(a, history=wrong), graph(first, sink), allow_method_replanning=False)
        protected = history.assign_attrs(split="final_test")
        with pytest.raises(ValueError, match="Protected|history"):
            p.run_graph(algorithm_context(a, history=protected), graph(first, sink), allow_method_replanning=False)
        with pytest.raises(ValueError, match="unit|history"):
            altered = history.copy(deep=True)
            altered[VAR].attrs["units"] = "degC"
            p.run_graph(algorithm_context(a, history=altered), graph(first, sink), allow_method_replanning=False)


def test_61_utc_hourly_resample_uses_actual_station_history():
    a = dataset("30min", 15, station=True, missing=(2, 3)).isel(lat=0, lon=0, drop=False)
    history = dataset("h", 72, earliest=PAST, station=True, measured=True, split="train")
    p = UnifiedAlgorithmPipeline(platform_registry())
    ctx = algorithm_context(a, history=history)
    result = p.run_graph(ctx, graph("temporal.semantic_resample", "baseline.temporal_hour_median",
                                   options={"target_time_frequency": "1h"}), allow_method_replanning=False)
    assert np.isfinite(result.data.dataset[VAR]).all()
    assert result.data.dataset[VAR].attrs["spatial_semantics"] == "point"
    assert result.data.dataset[VAR].sizes["time"] == 8
    assert result.data.dataset.attrs["entity_id"] == ENTITY
    assert result.report["resource_preparation"]["entity_history"]["actual_parent_verified"]
    assert result.report["trace"][-1]["outputs"]["field"]["metadata"]["report"]["filled"] > 0


def test_bridge_refuses_unknown_target_unproven_clock_area_totals_and_rate():
    a = dataset("D", 7, daily=True)
    op = StationSeriesBridge()
    assert not op.compatibility(algorithm_context(a, with_target=False, series_kind="daily_precipitation")).eligible
    c = a.copy(deep=True)
    c[VAR].attrs["time_basis"] = "LOCAL"
    assert not op.compatibility(algorithm_context(c, series_kind="daily_precipitation")).eligible
    c = a.copy(deep=True)
    c[VAR].attrs.update(cell_methods="area: sum")
    assert not op.compatibility(algorithm_context(c, series_kind="daily_precipitation")).eligible
    c = a.copy(deep=True)
    c[VAR].attrs.update(units="mm/hour", temporal_semantics="interval_mean")
    converted = op.run(algorithm_context(c, series_kind="daily_precipitation")).data.dataset
    expected = c[VAR].sel(lat=LOCATION[0], lon=LOCATION[1], method="nearest").values
    np.testing.assert_allclose(converted[VAR].values[:,0,0], expected * 24)
    c = c.drop_vars("time_bounds")
    assert not op.compatibility(algorithm_context(c, series_kind="daily_precipitation")).eligible


def _desktop_case(folder, datasets, request):
    from ecodata.desktop.scan import inventory

    rows, bindings = [], []
    for idx, ds in enumerate(datasets, 1):
        path = folder / f"raw-{idx}.nc"
        ds.to_netcdf(path)
        coverage = tuple(pd.Timestamp(ds.time.values[j]).timestamp() for j in (0,-1)) + (0, "gregorian")
        rows.append(dict(format="NetCDF", ref=(str(path), None, None, None), bytes=path.stat().st_size,
                         time_coverage=coverage, metadata=dict(ds.attrs), fields=[dict(name=VAR, unit=ds[VAR].attrs["units"])]))
        bindings.append(dict(id=f"source:{idx-1}", field_id=f"D{idx}.F1", variable=VAR,
                             resource_role=ds.attrs.get("ecodata_resource_role"), role=ds.attrs.get("source_role")))
    scan = dict(path=folder, signature=tuple(inventory(folder)), rows=rows)
    row = dict(task="station-series-desktop", scope=dict(variable=VAR), field_workflow=True,
               graph=request, field_bindings=bindings, resource_bindings={})
    return scan, row


def test_desktop_hourly_auto_finds_the_measured_train_station_and_locked_route(tmp_path):
    from io import BytesIO
    from ecodata.desktop import field_workflows
    from ecodata.desktop.workflow_sampling import Window

    active = dataset("h", 25, missing=(3,))
    history = dataset("h", 72, earliest=PAST, station=True, measured=True, split="train")
    history.attrs.update(ecodata_resource_role="training_reference", ecodata_resource_for="model_input",
                         ecodata_resource_variable=VAR)
    scan, row = _desktop_case(tmp_path, [active, history], graph("spatial.regrid.nearest", "baseline.temporal_hour_median"))
    # Only the grid axes are selected. The station and training resources are found
    # from approved, typed metadata, not graph parameters or a bridge instruction.
    row["resource_bindings"]["target_grid"] = "D1.F1"
    file, _, trial = field_workflows.execute(scan, row, window=Window("2025-03-01", "2025-03-02"))
    assert trial["resources"]["training_reference"]["method"] == "declared_task_field"
    assert trial["resources"]["entity_history"]["actual_parent_verified"]
    frozen = trial["public_executed_graph"]
    assert [n["algorithm"] for n in frozen["nodes"]] == [
        "spatial.regrid.nearest", "bridge.station_series", "baseline.temporal_hour_median"]
    final, _, _ = field_workflows.execute(scan, row, full=True, frozen_graph=frozen)
    for _, blob in (file, final):
        with xr.open_dataset(BytesIO(blob)) as product:
            assert product[VAR].attrs["spatial_semantics"] == "point_estimate"
            assert product[VAR+"__recovered"].isel(time=3).item() == 1


def test_desktop_eqm_matches_grid_train_prior_without_marking_point_measured(tmp_path):
    from io import BytesIO
    from ecodata.desktop import field_workflows
    from ecodata.desktop.workflow_sampling import Window

    active = dataset("D", 8, daily=True, missing=(2,), unit="mm")
    historical = dataset("D", 55, daily=True, earliest=PAST, split="train", unit="mm")
    reference = historical.copy(deep=True)
    reference[VAR].values += 2.1
    reference.attrs.update(source_id="independent-gauge-gridded-reference", source_role="measured")
    location_asset = dataset("D", 7, daily=True, station=True, measured=True, unit="mm/day")
    location_asset.attrs.update(ecodata_resource_role="station_series_target")
    for role, ds in (("historical_simulation", historical), ("training_reference", reference)):
        ds.attrs.update(ecodata_resource_role=role, ecodata_resource_for="model_input", ecodata_resource_variable=VAR)
    scan, row = _desktop_case(tmp_path, [active, historical, reference, location_asset],
                              graph("bias.xsdba_eqm", "reconstruction.daily_linear"))
    file, _, trial = field_workflows.execute(scan, row, window=Window("2025-03-01", "2025-03-08"))
    assert trial["resources"]["training_reference"]["method"] == "declared_task_field"
    assert trial["resources"]["historical_simulation"]["method"] == "declared_task_field"
    with xr.open_dataset(BytesIO(file[1])) as product:
        assert product[VAR].attrs["units"] == "mm/day"
        assert product[VAR].attrs["source_role"] == "model_estimate"
        assert product[VAR+"__recovered"].isel(time=2).item() == 1
