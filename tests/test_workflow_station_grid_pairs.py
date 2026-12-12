"""Numerical desktop proofs for the daily station/grid failure families."""
from copy import deepcopy
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.desktop.field_workflows import execute, selected_result, verify
from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
from ecodata.desktop.scan import Scanner


def _write(root, name, source, start, days, *, station=False, role=None, link=None,
           factor=1., holes=(), bad_bounds=False, right=False, bad_role=None, values=None, time_basis="UTC", station_id="genuine-gauge-1"):
    lat, lon = ([25.5], [-107.5]) if station else ([25., 25.5, 26.], [-108., -107.5, -107.])
    clock = pd.date_range(start, periods=days, freq="D")
    hi = clock + pd.Timedelta(days=1)
    stamp = hi if right else clock
    data = (np.arange(days, dtype=float) % 13 + 5)[:, None, None] * np.ones((1, len(lat), len(lon))) * factor
    if values is not None:
        data[:] = values
    if holes:
        data[list(holes)] = np.nan
    ds = xr.Dataset({"precip": (("time", "lat", "lon"), data, dict(
        units="mm/day", physical_variable="precipitation_amount", physical_definition="Water equivalent per one day",
        temporal_semantics="accumulation", spatial_semantics="point" if station else "cell_mean",
        data_kind="continuous"))}, coords=dict(lat=lat, lon=lon, time=stamp),
        attrs=dict(crs="EPSG:4326", source_id=source, time_basis=time_basis, entity_id=source))
    if station:
        ds.attrs.update(source_role=bad_role or "measured", station_id=station_id)
    if role:
        ds.attrs.update(ecodata_resource_role=role, ecodata_resource_for=link, ecodata_resource_variable="precip")
    if role in {"training_reference", "historical_simulation"}:
        ds.attrs.update(split="train", training_end=str(clock[-1].date()))
    ds["time_bounds"] = (("time", "nbounds"), np.column_stack([clock, hi]))
    ds.time.attrs.update(bounds="time_bounds", time_basis=time_basis)
    ds.time.encoding["units"] = ds.time_bounds.encoding["units"] = "days since 1990-01-01"
    if bad_bounds:
        ds.time_bounds.values[4, 1] += np.timedelta64(1, "D")
    ds.to_netcdf(root/name)
    return ds


def fixture(path, case, *, shift=0, right=False, bad_bounds=False, bad_role=None, omit_second_prior=False, time_basis="UTC", a_state_end="1998-06-30"):
    path.mkdir()
    current = _write(path, "application-grid.nc", "actual-grid", "2001-01-01", 180, factor=1+shift,
                     right=right, bad_bounds=bad_bounds, time_basis=time_basis)
    prior = _write(path, "prior-grid.nc", "actual-grid", "1999-01-01", 365,
                   role="historical_simulation", link="actual-grid", right=right)
    gauge = _write(path, "application-gauge.nc", "actual-gauge", "2001-01-01", 180, station=True,
                   factor=2.5, holes=(30, 58, 101) if case==54 else (17, 70, 101),
                   role="observations", link="actual-grid", right=right, bad_role=bad_role)
    # For weighted A the independent gauge has month-varying ratio against .75*x + .25*3*x.
    # Right-labelled dates must choose the month of the interval start.
    factors = (1 + pd.date_range("1999-01-01", periods=365).month.to_numpy()/10.)
    prior_y = (1.5*(np.arange(365)%13+5)*factors)[:,None,None] if case==54 else None
    _write(path, "prior-gauge.nc", "actual-gauge", "1999-01-01", 365, station=True,
           role="training_reference", link="actual-gauge", factor=2.5, right=right, values=prior_y)
    apps = ["application-grid.nc"]
    resources = dict()
    if case == 53:
        xr.Dataset({"mean_ratio": ((), 1.8)}, attrs=dict(ecodata_resource_role="state",
                   ecodata_resource_for="actual-grid", ecodata_resource_variable="precip",
                   calibration_source_id="actual-grid", training_end=a_state_end,
                   retained_entity_id="actual-grid", split="train", unit="mm/day")).to_netcdf(path/"old-a-state.nc")
        resources["fitted_state"] = "old-a-state.nc"
    if case == 54:
        _write(path, "support-grid.nc", "support-grid", "2001-01-01", 180, factor=3., right=right)
        if not omit_second_prior:
            _write(path, "support-prior.nc", "support-grid", "1999-01-01", 365,
                   role="historical_simulation", link="support-grid", factor=3., right=right)
        apps.append("support-grid.nc")
    if case in {42, 52, 57, 58}:
        target = xr.Dataset({"geometry": (("lat", "lon"), np.ones((2, 2)))},
                            coords=dict(lat=[25.25, 25.75], lon=[-107.75, -107.25]),
                            attrs=dict(crs="EPSG:4326"))
        target.to_netcdf(path/"target.nc")
        resources["target_grid"] = "target.nc"
    scan, _ = Scanner().scan(path)
    ids = {row["name"]: next(f"D{i}.F{j}" for j, field in enumerate(row["fields"], 1)
                            if field["name"] in {"precip", "geometry", "mean_ratio"}) for i, row in enumerate(scan["rows"], 1)}
    a_choice = {42: "spatial.nearest", 52: "spatial.xarray_min", 53: "bias.prior_series_ratio", 54: "fusion.primary_weighted_mean",
                57: "spatial.xarray_max", 58: "spatial.regrid.conservative", 59: "bridge.grid_to_points"}
    b_choice = {42: "ratio", 52: "monthly_ratio", 53: "affine", 54: "monthly_ratio", 57: "affine", 58: "ratio", 59: "affine"}
    a_params = {"primary_index": 0, "primary_share": .75} if case==54 else {"method":"linear"} if case==59 else {}
    a_parents = [ids[f] for f in apps] + ([ids["application-gauge.nc"]] if case == 59 else [])
    graph = dict(nodes=[dict(id="a", algorithm=a_choice[case], parents=a_parents, parameters=a_params),
                        dict(id="b", algorithm="fusion.station_grid_"+b_choice[case], parents=["a"], parameters={})],
                 output="b")
    ordered = list(dict.fromkeys([ids[f] for f in apps] + list(ids.values())))
    protocol = make_field_workflow_protocol(scan, {"fields": ordered}, {}, {})
    row = field_workflow_option(dict(graph=graph, resource_bindings={role:ids[name] for role,name in resources.items()}),
                                dict(id=f"station-grid-{case}", field_workflow_protocol=protocol))
    return scan, row, current, prior, gauge


def _out(scan, row, *, verified=False):
    if verified:
        verify(scan, [row])
        assert row["field_trial_passed"], row["field_trials"]
        result = selected_result(scan, row)
        (_, raw), = result["files"]
        report, = result["original_report"]
        assert "formal_acceptance" not in report
    else:
        (_, raw), _, report = execute(scan, row, full=True)
    with xr.open_dataset(BytesIO(raw)) as out:
        return out.load(), report


@pytest.mark.parametrize("case", [42, 53, 54, 58, 59])
def test_real_desktop_replays_original_background_and_uses_only_gauge_gaps(tmp_path, case):
    scan, row, current, _, gauge = fixture(tmp_path/"original", case, right=case == 54)
    result, report = _out(scan, row, verified=True)
    b = next(t for t in report["trace"] if t["operation"].startswith("fusion.station_grid_"))
    fit = b["outputs"]["field"]["metadata"]["report"]
    assert fit["filled"] == 3
    assert fit["historical_replay"]["operations"] == [row["graph"]["nodes"][0]["algorithm"]]
    assert fit["historical_replay"]["application_labels_used_for_fitting"] is False
    if case == 53:
        assert np.isclose(fit["coefficients"]["affine_slope"], 2.5/1.8)
    if case == 59:
        assert fit["sampling"]["operator"] == "actual grid_to_points linear model sampling"
        a = next(t for t in report["trace"] if t["operation"] == "bridge.grid_to_points")
        info = a["outputs"]["field"]["metadata"]
        assert info["field_state"]["spatial_semantics"] == "point_estimate"
        assert info["report"]["sampled_source_areal_support"] == "cell_mean"
    np.testing.assert_array_equal(result.time_bounds, gauge.time_bounds)
    holes = np.isnan(gauge.precip.values[:, 0, 0])
    np.testing.assert_array_equal(result.precip.values[~holes], gauge.precip.values[~holes])
    expected = (np.arange(180) % 13 + 5) * (
        1.5*(1+pd.date_range("2001-01-01", periods=180).month.to_numpy()/10.) if case==54 else 2.5)
    np.testing.assert_allclose(result.precip.values[holes, 0, 0], expected[holes])
    assert result.precip__recovered.values[:, 0, 0].sum() == 3
    changed, _ = _out(*fixture(tmp_path/"changed", case, shift=.5, right=case == 54)[:2])
    np.testing.assert_allclose(changed.precip.values[~holes], result.precip.values[~holes])
    assert (changed.precip.values[holes] > result.precip.values[holes]).all()


@pytest.mark.parametrize(("case", "fault", "message"), [
    (42, {"bad_role": "simulated"}, "measured provenance"),
    (42, {"time_basis": "local unverified"}, "same verified UTC"),
    (53, {"a_state_end": "1999-03-01"}, "predate both"),
    (42, {"bad_bounds": True}, "accumulation intervals"),
    (54, {"omit_second_prior": True}, "Missing checked earlier"),
    (52, {}, "No scientifically verified same-support"),
    (57, {}, "No scientifically verified same-support"),
])
def test_daily_bounds_support_and_measurement_blocks_are_not_bypassed(tmp_path, case, fault, message):
    scan, row, *_ = fixture(tmp_path/"blocked", case, **fault)
    with pytest.raises(ValueError, match=message):
        _out(scan, row)


@pytest.mark.parametrize("case", [51, 55])
def test_already_filled_actual_upstream_point_is_distinct_skip(tmp_path, case):
    scan, row, *_ = fixture(tmp_path/"complete", 42)
    folder = scan["path"]
    if case == 51:
        _write(folder, "fallback-point.nc", "separate-older-station-estimate", "2001-01-01", 180,
               station=True, factor=1.75, bad_role="point_estimate")
    ID = {}
    scan, _ = Scanner().scan(folder)
    for i, dataset in enumerate(scan["rows"],1):
        ID[dataset["name"]] = next(f"D{i}.F{j}" for j, field in enumerate(dataset["fields"],1)
                                    if field["name"] in {"precip", "geometry"})
    protocol = make_field_workflow_protocol(scan, {"fields":list(ID.values())}, {}, {})
    gauge, grid = ID["application-gauge.nc"], ID["application-grid.nc"]
    if case==51:
        # Only true upstream fallback outputs can trigger no-op. No removing or
        # replacing a retained measurement to manufacture a gap.
        first = dict(id="a", algorithm="fusion.series_missing_fallback", parents=[gauge, ID["fallback-point.nc"]],
                     parameters={"primary_index":0})
    else:
        first = dict(id="a", algorithm="fusion.station_grid_ratio", parents=[grid], parameters={})
    terminal = dict(id="b", algorithm="fusion.station_grid_"+("ratio" if case==51 else "monthly_ratio"),
                    parents=["a"], parameters={})
    row = field_workflow_option(dict(graph=dict(nodes=[first,terminal],output="b")),
                                dict(id=f"no-op-after-{case}",field_workflow_protocol=protocol))
    verify(scan, [row])
    assert row["execution_release"]["status"] == "no_operation_needed", row["field_trials"]
    assert row["field_trials"][-1]["failure"]["no_operation"]["executed"] is False


def test_actual_grid_can_fill_residual_hole_after_series_fallback(tmp_path):
    scan, _, _, _, gauge_data = fixture(tmp_path/"remaining", 42)
    folder = scan["path"]
    fallback = _write(folder, "fallback-point.nc", "separate-point-estimate", "2001-01-01", 180,
                      station=True, factor=1.75, bad_role="point_estimate", holes=(101,))
    scan, _ = Scanner().scan(folder)
    ids = {row["name"]: next(f"D{i}.F{j}" for j,field in enumerate(row["fields"],1)
                            if field["name"] in {"precip","geometry"}) for i,row in enumerate(scan["rows"],1)}
    protocol = make_field_workflow_protocol(scan, {"fields":list(ids.values())}, {}, {})
    graph = dict(nodes=[
        dict(id="a",algorithm="fusion.series_missing_fallback",parents=[ids["application-gauge.nc"],ids["fallback-point.nc"]],
             parameters={"primary_index":0}),
        dict(id="b",algorithm="fusion.station_grid_ratio",parents=["a"],parameters={})],output="b")
    row = field_workflow_option(dict(graph=graph),dict(id="remaining-gap",field_workflow_protocol=protocol))
    out,_ = _out(scan,row)
    assert out.precip[101,0,0].item() == 2.5*(101%13+5)
    assert out.precip[17,0,0].item() == fallback.precip[17,0,0].item()
    assert out.precip[23,0,0].item() == gauge_data.precip[23,0,0].item()
    assert out.precip__recovered[:,0,0].sum().item() == 3


@pytest.mark.parametrize("mode", ["residual", "complete", "unmeasured", "conflicting_id"])
def test_verified_nearest_point_then_station_grid_only_fills_real_remaining_days(tmp_path, mode):
    current = _write(tmp_path, "grid.nc", "current-grid", "2001-01-01", 36)
    point = _write(tmp_path, "gauge.nc", "real-gauge", "2001-01-01", 36, station=True,
                   role="observations", link="current-grid", factor=1.1, holes=(6, 20, 21),
                   bad_role="simulation" if mode == "unmeasured" else None,
                   station_id="other-id" if mode == "conflicting_id" else "real-gauge")
    _write(tmp_path, "earlier-grid.nc", "current-grid", "2000-01-01", 36,
           role="historical_simulation", link="current-grid")
    _write(tmp_path, "earlier-gauge.nc", "real-gauge", "2000-01-01", 36, station=True,
           role="training_reference", link="real-gauge", factor=2.15, station_id="real-gauge")
    scan, _ = Scanner().scan(tmp_path)
    ids = {row["name"]: next(f"D{i}.F{j}" for j, field in enumerate(row["fields"], 1)
                            if field["name"] == "precip") for i, row in enumerate(scan["rows"], 1)}
    protocol = make_field_workflow_protocol(scan, {"fields": list(ids.values())}, {}, {})
    graph = dict(nodes=[
        dict(id="a", algorithm="reconstruction.daily_nearest", parents=[ids["gauge.nc"]],
             parameters={} if mode == "complete" else {"max_gap_days": 1}),
        dict(id="b", algorithm="fusion.station_grid_ratio", parents=["a"], parameters={})], output="b")
    row = field_workflow_option(dict(graph=graph), dict(id="nearest-daily-to-grid",
                               field_workflow_protocol=protocol))
    if mode == "residual":
        out, report = _out(scan, row, verified=True)
        actual = out.precip.values[:, 0, 0]
        original = point.precip.values[:, 0, 0]
        retained = np.isfinite(original)
        np.testing.assert_array_equal(actual[retained], original[retained])
        assert actual[6] == original[5]
        np.testing.assert_allclose(actual[20:22], current.precip.values[20:22, 1, 1] * 2.15)
        np.testing.assert_array_equal(out.precip__recovered.values[:, 0, 0], ~retained)
        [node] = [step for step in report["trace"] if step["operation"] == "fusion.station_grid_ratio"]
        assert node["outputs"]["field"]["metadata"]["report"]["filled"] == 2
    else:
        verify(scan, [row])
        failure = row["field_trials"][-1]["failure"]
        if mode == "complete":
            assert row["execution_release"]["status"] == "no_operation_needed"
            assert failure["no_operation"]["executed"] is False
        else:
            assert row["execution_release"]["status"] == "failed"
            assert ("measured provenance" if mode == "unmeasured" else "station/entity ID") in failure["reason"]


@pytest.mark.parametrize(("method", "fault"), [
    ("monthly_ratio", None), ("affine", None), ("monthly_ratio", "point"),
    ("monthly_ratio", "protected_prior"), ("affine", "unverified_model"),
])
def test_explicit_model_projection_replays_before_station_grid_prior_fit(tmp_path, method, fault):
    from ecodata.algorithms.station_grid_workflow import NONNEGATIVE_PROJECTION

    t = pd.date_range("1999-01-01", periods=365, freq="D")
    clock = pd.date_range("2001-01-01", periods=65, freq="D")
    before = (3. + np.arange(len(t)) % 17)
    current = (4. + np.arange(len(clock)) % 11)
    before[t.day == 10] = -2.
    current[4] = -3.
    x = _write(tmp_path, "model.nc", "pure-model", str(clock[0].date()), len(clock),
               values=current[:, None, None])
    h = _write(tmp_path, "model-history.nc", "pure-model", str(t[0].date()), len(t),
               role="historical_simulation", link="pure-model", values=before[:, None, None])
    x.attrs["source_role"] = "measured" if fault == "unverified_model" else "simulation"
    h.attrs["source_role"] = "simulation"
    if fault == "point":
        x = x.isel(lat=[1], lon=[1])
        x.precip.attrs["spatial_semantics"] = "point_estimate"
    if fault == "protected_prior":
        h.attrs["split"] = "final_test"
    x.to_netcdf(tmp_path / "model.nc")
    h.to_netcdf(tmp_path / "model-history.nc")
    affine = method == "affine"
    observed = np.maximum(before, 0.) * (1.6 if affine else 1.3 + t.month.to_numpy()/15)
    if affine:
        observed += 0.75
    _write(tmp_path, "gauge-history.nc", "physical-gauge", str(t[0].date()), len(t), station=True,
           role="training_reference", link="physical-gauge", values=observed[:, None, None])
    holes = np.asarray([4, 32, 49])
    g = _write(tmp_path, "gauge.nc", "physical-gauge", str(clock[0].date()), len(clock), station=True,
               role="observations", link="pure-model", factor=2., holes=tuple(holes))
    scan, _ = Scanner().scan(tmp_path)
    ids = {r["name"]: next(f"D{i}.F{j}" for j,f in enumerate(r["fields"],1) if f["name"]=="precip")
           for i,r in enumerate(scan["rows"],1)}
    protocol = make_field_workflow_protocol(scan, {"fields":list(ids.values())}, {}, {})
    grid_id = ids["model.nc"]
    b = "fusion.station_grid_"+method
    graph = dict(nodes=[dict(id="a", algorithm=NONNEGATIVE_PROJECTION,parents=[grid_id],parameters={}),
                        dict(id="b", algorithm=b,parents=["a"],parameters={})],output="b")
    row = field_workflow_option(dict(graph=graph),
               dict(id="scoped-paired-projection",field_workflow_protocol=protocol))
    if fault:
        verify(scan, [row])
        reason = {"point":"actual rectilinear model grid","protected_prior":"Missing checked earlier",
                  "unverified_model":"declared original model"}[fault]
        assert not row["field_trial_passed"] and reason in row["field_trials"][-1]["failure"]["reason"]
        return
    ds, report = _out(scan, row, verified=True)
    prev = g.precip.values[:,0,0]; filled = ds.precip.values[:,0,0]
    np.testing.assert_array_equal(filled[np.isfinite(prev)],prev[np.isfinite(prev)])
    expected = np.maximum(current,0.) * (1.6 if affine else 1.3+clock.month.to_numpy()/15)
    if affine: expected += .75
    np.testing.assert_allclose(filled[holes], expected[holes],atol=1e-9)
    np.testing.assert_array_equal(ds.precip__recovered.values[:,0,0],np.isnan(prev))
    fit = next(x["outputs"]["field"]["metadata"]["report"] for x in report["trace"] if x["operation"]==b)
    assert fit["training_pairs"]==365 and fit["historical_replay"]["identical_nonnegative_projection"] == {
        "current_cells_projected":9, "earlier_cells_projected":108}


@pytest.mark.parametrize("mode", ["partial", "complete", "model_instead_of_gauge", "wrong_station"])
def test_verified_station_grid_then_independent_observed_fallback(tmp_path, mode):
    site = "one-surveyed-station"
    model = _write(tmp_path, "model.nc", "model-grid", "2001-01-01", 90,
                   holes=(43,) if mode != "complete" else ())
    _write(tmp_path, "model-history.nc", "model-grid", "1999-01-01", 365,
           role="historical_simulation", link="model-grid")
    g = _write(tmp_path, "gauge.nc", "current-primary-gauge", "2001-01-01", 90, station=True,
               station_id=site, role="observations", link="model-grid", factor=2.7, holes=(9,43))
    prior = _write(tmp_path, "gauge-history.nc", "current-primary-gauge", "1999-01-01", 365, station=True,
                   station_id=site, role="training_reference", link="current-primary-gauge", factor=2.4)
    auxiliary = _write(tmp_path, "auxiliary.nc", "unique-original-gauge", "2001-01-01", 90, station=True,
                       station_id="wrong-place" if mode=="wrong_station" else site, factor=1.5,
                       bad_role="simulation" if mode=="model_instead_of_gauge" else None)
    for name, ds in [("gauge.nc",g),("gauge-history.nc",prior),("auxiliary.nc",auxiliary)]:
        ds.attrs["entity_id"] = ds.attrs["station_id"]
        ds.to_netcdf(tmp_path/name)
    scan, _ = Scanner().scan(tmp_path)
    ids = {r["name"]: next(f"D{i}.F{j}" for j,f in enumerate(r["fields"],1) if f["name"]=="precip")
           for i,r in enumerate(scan["rows"],1)}
    protocol = make_field_workflow_protocol(scan, {"fields":list(ids.values())}, {}, {})
    graph = dict(nodes=[
        dict(id="a",algorithm="fusion.station_grid_monthly_ratio",parents=[ids["model.nc"]],parameters={"sampling":"nearest"}),
        dict(id="b",algorithm="fusion.series_missing_fallback",parents=["a",ids["auxiliary.nc"]],
             parameters={"primary_index":0})],output="b")
    row = field_workflow_option(dict(graph=graph),
                dict(id="independent-observed-gap",field_workflow_protocol=protocol))
    if mode != "partial":
        verify(scan,[row])
        issue = row["field_trials"][-1]["failure"]
        if mode == "complete":
            assert row["execution_release"]["status"] == "no_operation_needed"
            assert issue["no_operation"]["executed"] is False and issue["retained_input"] == 0
        else:
            assert not row["field_trial_passed"]
            reason = "measured provenance" if mode == "model_instead_of_gauge" else "same station ID"
            assert reason in issue["reason"]
        return
    out, report = _out(scan, row, verified=True)
    original = g.precip.values[:,0,0]
    kept = np.isfinite(original)
    actual = out.precip.values[:,0,0]
    np.testing.assert_array_equal(actual[kept],original[kept])
    np.testing.assert_allclose(actual[[9,43]], [2.4*model.precip.values[9,1,1],auxiliary.precip.values[43,0,0]])
    np.testing.assert_array_equal(out.time_bounds,g.time_bounds)
    np.testing.assert_array_equal(np.flatnonzero(out.precip__recovered.values[:,0,0]),[9])
    np.testing.assert_array_equal(np.flatnonzero(out.precip__fallback_observed.values[:,0,0]),[43])
    fit = next(x["outputs"]["field"]["metadata"]["report"] for x in report["trace"]
               if x["operation"]=="fusion.series_missing_fallback")
    assert fit["filled"]==1 and fit["independent_measured_fallback"]


@pytest.mark.parametrize("mode", ["leading_gap", "complete", "modeled_source"])
def test_measured_forward_fill_then_station_grid_respects_actual_remaining_gaps(tmp_path, mode):
    current = _write(tmp_path,"grid.nc","forecast-grid","2001-01-01",48)
    holes = (5,) if mode == "complete" else (0,5)
    gauge = _write(tmp_path,"gauge.nc","same-station","2001-01-01",48,station=True,
                   station_id="same-station",role="observations",link="forecast-grid",factor=1.2,holes=holes,
                   bad_role="simulation" if mode == "modeled_source" else None)
    _write(tmp_path,"historical-model.nc","forecast-grid","2000-01-01",60,
           role="historical_simulation",link="forecast-grid")
    _write(tmp_path,"earlier-gauge.nc","same-station","2000-01-01",60,station=True,
           station_id="same-station",role="training_reference",link="same-station",factor=1.75)
    scan,_=Scanner().scan(tmp_path)
    fields={r["name"]:next(f"D{i}.F{j}" for j,f in enumerate(r["fields"],1) if f["name"]=="precip")
            for i,r in enumerate(scan["rows"],1)}
    protocol=make_field_workflow_protocol(scan,{"fields":list(fields.values())},{},{})
    graph=dict(nodes=[
        dict(id="a",algorithm="reconstruction.daily_ffill",parents=[fields["gauge.nc"]],parameters={}),
        dict(id="b",algorithm="fusion.station_grid_ratio",parents=["a"],parameters={})],output="b")
    row=field_workflow_option(dict(graph=graph),
            dict(id="non-extrapolating-measured-forward",field_workflow_protocol=protocol))
    if mode!="leading_gap":
        verify(scan,[row])
        failure=row["field_trials"][-1]["failure"]
        if mode=="complete":
            assert row["execution_release"]["status"]=="no_operation_needed"
            assert failure["no_operation"]["executed"] is False
        else:
            assert not row["field_trial_passed"] and "measured provenance" in failure["reason"]
        return
    out,report=_out(scan,row,verified=True)
    before=gauge.precip.values[:,0,0];after=out.precip.values[:,0,0]
    still_observed=np.isfinite(before)
    np.testing.assert_array_equal(after[still_observed],before[still_observed])
    assert after[5]==before[4]
    np.testing.assert_allclose(after[0],current.precip.values[0,1,1]*1.75)
    np.testing.assert_array_equal(out.time_bounds,gauge.time_bounds)
    np.testing.assert_array_equal(np.flatnonzero(out.precip__recovered.values[:,0,0]),[0,5])
    proof={n["operation"]:n["outputs"]["field"]["metadata"]["report"] for n in report["trace"]
           if n["operation"] in {"reconstruction.daily_ffill","fusion.station_grid_ratio"}}
    assert proof["reconstruction.daily_ffill"]["remaining_missing"]==1
    assert proof["fusion.station_grid_ratio"]["filled"]==1


@pytest.mark.parametrize("mode", ["leading_gap", "complete", "modeled_source"])
def test_measured_daily_linear_then_monthly_station_grid_leaves_real_boundary_holes_to_B(tmp_path, mode):
    current = _write(tmp_path,"grid.nc","forecast-grid","2001-01-01",48)
    holes = (5,) if mode == "complete" else (0,1,5)
    gauge = _write(tmp_path,"gauge.nc","same-station","2001-01-01",48,station=True,
                   station_id="same-station",role="observations",link="forecast-grid",factor=1.2,holes=holes,
                   bad_role="simulation" if mode == "modeled_source" else None)
    _write(tmp_path,"historical-model.nc","forecast-grid","1999-01-01",365,
           role="historical_simulation",link="forecast-grid")
    _write(tmp_path,"earlier-gauge.nc","same-station","1999-01-01",365,station=True,
           station_id="same-station",role="training_reference",link="same-station",factor=1.75)
    scan,_=Scanner().scan(tmp_path)
    fields={r["name"]:next(f"D{i}.F{j}" for j,f in enumerate(r["fields"],1) if f["name"]=="precip")
            for i,r in enumerate(scan["rows"],1)}
    protocol=make_field_workflow_protocol(scan,{"fields":list(fields.values())},{},{})
    graph=dict(nodes=[
        dict(id="a",algorithm="reconstruction.daily_linear",parents=[fields["gauge.nc"]],parameters={}),
        dict(id="b",algorithm="fusion.station_grid_monthly_ratio",parents=["a"],parameters={})],output="b")
    row=field_workflow_option(dict(graph=graph),
            dict(id="non-extrapolating-measured-linear",field_workflow_protocol=protocol))
    if mode!="leading_gap":
        verify(scan,[row])
        failure=row["field_trials"][-1]["failure"]
        if mode=="complete":
            assert row["execution_release"]["status"]=="no_operation_needed"
            assert failure["no_operation"]["executed"] is False
        else:
            assert not row["field_trial_passed"] and "measured provenance" in failure["reason"]
        return
    out,report=_out(scan,row,verified=True)
    before=gauge.precip.values[:,0,0];after=out.precip.values[:,0,0]
    still_observed=np.isfinite(before)
    np.testing.assert_array_equal(after[still_observed],before[still_observed])
    assert after[5]==(before[4]+before[6])/2
    np.testing.assert_allclose(after[:2],current.precip.values[:2,1,1]*1.75)
    np.testing.assert_array_equal(out.time_bounds,gauge.time_bounds)
    np.testing.assert_array_equal(np.flatnonzero(out.precip__recovered.values[:,0,0]),[0,1,5])
    proof={n["operation"]:n["outputs"]["field"]["metadata"]["report"] for n in report["trace"]
           if n["operation"] in {"reconstruction.daily_linear","fusion.station_grid_monthly_ratio"}}
    assert proof["reconstruction.daily_linear"]["remaining_missing"]==2
    assert proof["fusion.station_grid_monthly_ratio"]["filled"]==2


@pytest.mark.parametrize("complete", [False, True])
def test_nearest_daily_cutoff_monthly_station_grid_respects_uncovered_utc_boundaries(tmp_path, complete):
    grid = _write(tmp_path, "current-grid.nc", "forecast", "2001-01-30", 48, right=True)
    primary = _write(tmp_path, "current-gauge.nc", "gauge", "2001-01-30", 48, right=True, station=True,
                     station_id="gauge", role="observations", link="forecast", factor=2.5, holes=(0,1,7,45,46,47))
    _write(tmp_path, "older-grid.nc", "forecast", "1999-01-01", 365, right=True,
           role="historical_simulation", link="forecast")
    time = pd.date_range("1999-01-01", periods=365, freq="D")
    history = ((1.+time.month.to_numpy()/10.)*(np.arange(365)%13+5))[:,None,None]
    _write(tmp_path, "older-gauge.nc", "gauge", "1999-01-01", 365, right=True,
           station_id="gauge", station=True, role="training_reference", link="gauge", values=history)
    ingress, _ = Scanner().scan(tmp_path)
    fields = {r["name"]: next(f"D{i}.F{j}" for j, f in enumerate(r["fields"], 1) if f["name"]=="precip")
              for i, r in enumerate(ingress["rows"], 1)}
    protocol = make_field_workflow_protocol(ingress, {"fields":list(fields.values())}, {}, {})
    graph = dict(nodes=[
        dict(id="nearest", algorithm="reconstruction.daily_nearest", parents=[fields["current-gauge.nc"]],
             parameters={"max_gap_days":3 if complete else 1}),
        dict(id="monthly", algorithm="fusion.station_grid_monthly_ratio", parents=["nearest"],
             parameters={"sampling":"nearest"})], output="monthly")
    row = field_workflow_option(dict(graph=graph), dict(id="finite-nearest-cutoff", field_workflow_protocol=protocol))
    if complete:
        verify(ingress,[row])
        assert row["execution_release"]["status"]=="no_operation_needed"
        assert row["field_trials"][-1]["failure"]["no_operation"]["executed"] is False
        return
    result,report=_out(ingress,row,verified=True)
    original=primary.precip.values[:,0,0]; actual=result.precip.values[:,0,0]
    retained=np.isfinite(original)
    np.testing.assert_array_equal(actual[retained],original[retained])
    np.testing.assert_array_equal(result.time_bounds,primary.time_bounds)
    np.testing.assert_array_equal(np.flatnonzero(result.precip__recovered.values[:,0,0]),[0,1,7,45,46,47])
    assert actual[7]==original[6]
    boundary=[0,1,45,46,47]
    lower=pd.DatetimeIndex(primary.time_bounds.values[:,0]).month.to_numpy()
    np.testing.assert_allclose(actual[boundary],grid.precip.values[boundary,1,1]*(1+lower[boundary]/10.))
    receipts={s["operation"]:s["outputs"]["field"]["metadata"]["report"] for s in report["trace"]
              if s["operation"] in {n["algorithm"] for n in graph["nodes"]}}
    assert receipts[graph["nodes"][0]["algorithm"]]["filled"]==1
    assert receipts[graph["nodes"][1]["algorithm"]]["filled"]==5


def test_primary_weighted_rejects_actual_mixed_station_grid_in_either_position(tmp_path):
    from ecodata.algorithms.contracts import AlgorithmContext
    from ecodata.algorithms.platform_search import platform_registry
    from ecodata.core.schemas import EcoDataBundle

    scan, row, _, _, raw = fixture(tmp_path/"input", 54)
    product, _ = _out(scan,row,verified=True)
    # A really is the station-grid product, not a mocked calibration label.
    retained=raw.precip.notnull().values
    np.testing.assert_array_equal(product.precip.values[retained],raw.precip.values[retained])
    np.testing.assert_array_equal(np.flatnonzero(product.precip__recovered.values[:,0,0]),[30,58,101])
    peer = raw[["precip","time_bounds"]].copy(deep=True)
    peer["precip"] = xr.full_like(peer.precip, 142.)
    peer.attrs={"source_id":"independent-forecast-at-same-station","source_role":"simulation",
                "crs":"EPSG:4326","time_basis":"UTC","station_id":raw.attrs["station_id"]}
    plug=platform_registry().get("fusion.primary_weighted_mean")
    for pair in [(product,peer),(peer,product)]:
        ctx=AlgorithmContext(tuple(EcoDataBundle(ds) for ds in pair),"precip","continuous",
                             parameters={"primary_index":0,"primary_share":.72})
        assert not plug.compatibility(ctx).eligible
        with pytest.raises(ValueError,match="protect retained observations"):
            plug.run(ctx)


def test_registered_bilinear_station_sampling_uses_same_actual_current_and_prior_stencil(tmp_path):
    y, x = np.mgrid[:3, :3]
    stencil = 2.1*y + 3.2*x + 1.5*x*y
    nt, nh = 61, 365
    current_values = ((9.+np.arange(nt)%17)[:,None,None] + stencil)
    earlier_values = ((4.+np.arange(nh)%13)[:,None,None] + stencil)
    current = _write(tmp_path, "a-current.nc", "forecast", "2001-01-30", nt, right=True,
                     values=current_values)
    gauge = _write(tmp_path, "b-gauge.nc", "instrument", "2001-01-30", nt, right=True,
                   station=True, role="observations", link="forecast", station_id="instrument", holes=(3,18,31))
    earlier = _write(tmp_path, "c-history-grid.nc", "forecast", "1999-01-01", nh, right=True,
                     role="historical_simulation", link="forecast", values=earlier_values)
    y1, x1 = [25.11,25.77],[-107.86,-107.22]
    def sample(ds):
        return ds.precip.interp(lat=y1,lon=x1).interp(lat=25.5,lon=-107.5).values
    independent_earlier_observed = (1.6*sample(earlier)+1.1)[:,None,None]
    _write(tmp_path, "d-history-point.nc", "instrument", "1999-01-01", nh, right=True,
           station=True, station_id="instrument", role="training_reference", link="instrument",
           values=independent_earlier_observed)
    xr.Dataset({"geometry":(("lat","lon"),np.ones((2,2)))},coords=dict(lat=y1,lon=x1),
               attrs=dict(crs="EPSG:4326")).to_netcdf(tmp_path/"e-target.nc")
    scan,_=Scanner().scan(tmp_path)
    fields={r["name"]:next(f"D{i}.F{j}" for j,f in enumerate(r["fields"],1)
                          if f["name"] in {"precip","geometry"})
            for i,r in enumerate(scan["rows"],1)}
    protocol=make_field_workflow_protocol(scan,{"fields":list(fields.values())},{},{})
    g=dict(nodes=[dict(id="a",algorithm="spatial.bilinear",parents=[fields["a-current.nc"]],parameters={}),
                  dict(id="b",algorithm="fusion.station_grid_affine",parents=["a"],
                       parameters={"sampling":"bilinear"})],output="b")
    row=field_workflow_option(dict(graph=g,resource_bindings={"target_grid":fields["e-target.nc"]}),
                              dict(id="registered-bilinear-point",field_workflow_protocol=protocol))
    result,report=_out(scan,row,verified=True)
    original=gauge.precip.values[:,0,0]
    out=result.precip.values[:,0,0]
    measured=np.isfinite(original)
    np.testing.assert_array_equal(out[measured],original[measured])
    np.testing.assert_allclose(out[~measured],1.6*sample(current)[~measured]+1.1)
    np.testing.assert_array_equal(result.time_bounds,gauge.time_bounds)
    node=next(t for t in report["trace"] if t["operation"]=="fusion.station_grid_affine")
    fit=node["outputs"]["field"]["metadata"]["report"]
    assert fit["sampling"]["operator"]=="xarray linear grid covariate sampling"
    assert fit["historical_replay"]["operations"]==["spatial.bilinear"] and fit["training_pairs"]==365


@pytest.mark.parametrize("mode", ["matched", "wrong_earlier_bounds", "wrong_target_bounds"])
def test_conservative_monthly_station_background_accepts_only_verified_areal_footprints(tmp_path, mode):
    nt, nh = 52, 365
    current = _write(tmp_path,"a-grid.nc","areal-model","2022-01-29",nt,right=True)
    gauge = _write(tmp_path,"b-gauge.nc","observing-site","2022-01-29",nt,right=True,station=True,
                   station_id="observing-site",role="observations",link="areal-model",holes=(2,10,40),factor=1.4)
    older = _write(tmp_path,"c-older-grid.nc","areal-model","2020-01-01",nh,right=True,
                   role="historical_simulation",link="areal-model")
    earlier_clock=pd.date_range("2020-01-01",periods=nh,freq="D")
    prior_gauge=((np.arange(nh)%13+5)*(1.5+earlier_clock.month.to_numpy()/10.))[:,None,None]
    _write(tmp_path,"d-older-gauge.nc","observing-site","2020-01-01",nh,right=True,station=True,
           station_id="observing-site",role="training_reference",link="observing-site",values=prior_gauge)
    target=xr.Dataset({"geometry":(("lat","lon"),np.zeros((2,2)))},coords=dict(lat=[25.25,25.75],lon=[-107.75,-107.25]),
                      attrs=dict(crs="EPSG:4326"))
    for name,ds in [("a-grid.nc",current),("c-older-grid.nc",older),("e-target.nc",target)]:
        for axis in ("lat","lon"):
            k=axis+"_bounds"; xy=ds[axis].values
            ds[k]=((axis,"xy_bound"),np.stack([xy-.25,xy+.25],axis=-1))
            ds[axis].attrs["bounds"]=k
        if (mode,name) in {("wrong_earlier_bounds","c-older-grid.nc"),("wrong_target_bounds","e-target.nc")}:
            ds.lat_bounds.values[0,0]-=.12
        ds.to_netcdf(tmp_path/name)
    scan,_=Scanner().scan(tmp_path)
    fields={row["name"]:next(f"D{i}.F{j}" for j,f in enumerate(row["fields"],1) if f["name"] in {"precip","geometry"})
            for i,row in enumerate(scan["rows"],1)}
    protocol=make_field_workflow_protocol(scan,{"fields":list(fields.values())},{},{})
    graph=dict(nodes=[
        dict(id="a",algorithm="spatial.regrid.conservative",parents=[fields["a-grid.nc"]],parameters={}),
        dict(id="b",algorithm="fusion.station_grid_monthly_ratio",parents=["a"],parameters={"sampling":"nearest"})],output="b")
    row=field_workflow_option(dict(graph=graph,resource_bindings={"target_grid":fields["e-target.nc"]}),
             dict(id="explicit-matching-conservative-area",field_workflow_protocol=protocol))
    if mode!="matched":
        verify(scan,[row])
        assert not row["field_trial_passed"]
        assert "spatial bounds disagree" in row["field_trials"][-1]["failure"]["reason"]
        return
    final,report=_out(scan,row,verified=True)
    old=gauge.precip.values[:,0,0]; actual=final.precip.values[:,0,0]
    missing=np.isnan(old)
    np.testing.assert_array_equal(actual[~missing],old[~missing])
    lower=pd.DatetimeIndex(gauge.time_bounds.values[:,0]).month.to_numpy()
    np.testing.assert_allclose(actual[missing],(current.precip.values[:,1,1]*(1.5+lower/10))[missing])
    np.testing.assert_array_equal(final.time_bounds,gauge.time_bounds)
    assert final.precip.attrs["spatial_semantics"]=="point"
    rec=next(x["outputs"]["field"]["metadata"]["report"] for x in report["trace"] if x["operation"]==graph["nodes"][1]["algorithm"])
    assert rec["historical_replay"]["operations"]==[graph["nodes"][0]["algorithm"]] and rec["training_pairs"]==365


@pytest.mark.parametrize(("upstream","downstream"),[
    ("spatial.nearest","fusion.station_grid_monthly_ratio"),
    ("spatial.bilinear","fusion.station_grid_ratio"),
    ("spatial.regrid.bilinear","fusion.station_grid_ratio"),
])
@pytest.mark.parametrize("crs",["EPSG:4326","EPSG:3857"])
def test_station_grid_centre_replay_checks_target_georeference_before_fitting(tmp_path,upstream,downstream,crs):
    nt, nh = 42, 366
    cur = _write(tmp_path,"a-grid.nc","actual-model","2023-05-30",nt,right=True)
    gauge = _write(tmp_path,"b-current-gauge.nc","real-instrument","2023-05-30",nt,right=True,station=True,
                   station_id="real-instrument",role="observations",link="actual-model",holes=(1,11,34))
    _write(tmp_path,"c-prior-grid.nc","actual-model","2020-01-01",nh,right=True,
           role="historical_simulation",link="actual-model")
    _write(tmp_path,"d-prior-gauge.nc","real-instrument","2020-01-01",nh,right=True,station=True,
           station_id="real-instrument",role="training_reference",link="real-instrument",factor=2.15)
    # Identical numeric axes do not license interpreting Web Mercator metres as degrees.
    xr.Dataset({"geometry":(("lat","lon"),np.zeros((2,2)))},coords=dict(lat=[25.2,25.7],lon=[-107.8,-107.3]),
               attrs=dict(crs=crs)).to_netcdf(tmp_path/"e-target.nc")
    scan,_=Scanner().scan(tmp_path)
    ids={r["name"]:next(f"D{i}.F{j}" for j,f in enumerate(r["fields"],1) if f["name"] in {"precip","geometry"})
         for i,r in enumerate(scan["rows"],1)}
    rules=make_field_workflow_protocol(scan,{"fields":list(ids.values())},{},{})
    graph=dict(nodes=[
        dict(id="a",algorithm=upstream,parents=[ids["a-grid.nc"]],parameters={}),
        dict(id="b",algorithm=downstream,parents=["a"],parameters={"sampling":"nearest"})],output="b")
    row=field_workflow_option(dict(graph=graph,resource_bindings={"target_grid":ids["e-target.nc"]}),
                             dict(id="target-crs-must-match-actual-grid",field_workflow_protocol=rules))
    if crs != "EPSG:4326":
        verify(scan,[row])
        assert not row["field_trial_passed"]
        assert "target CRS differs" in row["field_trials"][-1]["failure"]["reason"]
        return
    ds,report=_out(scan,row,verified=True)
    base,after=gauge.precip.values[:,0,0],ds.precip.values[:,0,0]
    present=np.isfinite(base)
    np.testing.assert_array_equal(after[present],base[present])
    np.testing.assert_allclose(after[~present],2.15*cur.precip.values[:,1,1][~present])
    np.testing.assert_array_equal(ds.time_bounds,gauge.time_bounds)
    fit=next(t["outputs"]["field"]["metadata"]["report"] for t in report["trace"] if t["operation"]==downstream)
    assert fit["historical_replay"]["operations"]==[upstream] and fit["training_pairs"]==366


@pytest.mark.parametrize("fault", [None, "non_model", "missing_child", "different_bounds"])
def test_station_ratio_uses_only_actual_nested_model_medians_and_original_gauge(tmp_path, fault):
    nt, nh = 60, 366
    cur = _write(tmp_path,"a-grid.nc","native-model","2022-01-30",nt,right=True)
    earlier = _write(tmp_path,"c-older-grid.nc","native-model","2020-01-01",nh,right=True,
                     role="historical_simulation",link="native-model")
    yg,xg=np.mgrid[:4,:4]
    offsets=.27*yg**2+.9*xg**2+.7*yg*xg
    lat,lon=np.array([24.75,25.25,25.75,26.25]),np.array([-108.25,-107.75,-107.25,-106.75])
    def bounds(ds,width):
        for axis in ("lat","lon"):
            coordinate=ds[axis].values
            name=axis+"_bounds"
            ds[name]=((axis,"edge"),np.column_stack((coordinate-width/2,coordinate+width/2)))
            ds[axis].attrs["bounds"]=name
        return ds
    def build(ds):
        original=ds.precip
        time_series=original.values[:,0,0]
        result=ds.drop_dims(["lat","lon"]).assign_coords(lat=lat,lon=lon)
        result["precip"]=(("time","lat","lon"),time_series[:,None,None]+offsets,original.attrs)
        return bounds(result.assign_attrs(source_role="simulation"),.5)
    cur,earlier=map(build,(cur,earlier))
    exact=np.median(cur.precip.values[:,:2,:2],axis=(1,2))
    past=np.median(earlier.precip.values[:,:2,:2],axis=(1,2))
    gauge=_write(tmp_path,"b-gauge.nc","independent-gauge","2022-01-30",nt,right=True,station=True,
                 station_id="independent-gauge",role="observations",link="native-model",holes=(2,17,40))
    held=_write(tmp_path,"d-earlier-gauge.nc","independent-gauge","2020-01-01",nh,right=True,station=True,
                 station_id="independent-gauge",role="training_reference",link="independent-gauge",
                 values=(1.73*past)[:,None,None])
    site={"lat":[25.18],"lon":[-107.82]}
    gauge=gauge.assign_coords(**site);held=held.assign_coords(**site)
    target=bounds(xr.Dataset({"geometry":(("lat","lon"),np.zeros((2,2)))},
                             coords={"lat":[25.,26.],"lon":[-108.,-107.]},attrs={"crs":"EPSG:4326"}),1.)
    if fault=="non_model":
        cur.attrs["source_role"]="measured"
    if fault=="missing_child":
        cur.precip.values[34,0,0]=np.nan
    if fault=="different_bounds":
        earlier.lon_bounds.values[0,0]-=.08
    for name,ds in [("a-grid.nc",cur),("b-gauge.nc",gauge),("c-older-grid.nc",earlier),
                    ("d-earlier-gauge.nc",held),("e-target.nc",target)]:
        ds.to_netcdf(tmp_path/name)
    scan,_=Scanner().scan(tmp_path)
    selected={r["name"]:next(f"D{i}.F{j}" for j,f in enumerate(r["fields"],1) if f["name"] in {"precip","geometry"})
              for i,r in enumerate(scan["rows"],1)}
    protocol=make_field_workflow_protocol(scan,{"fields":list(selected.values())},{},{})
    graph=dict(nodes=[dict(id="median",algorithm="spatial.xarray_median",parents=[selected["a-grid.nc"]],parameters={}),
                     dict(id="ratio",algorithm="fusion.station_grid_ratio",parents=["median"],
                          parameters={"sampling":"nearest"})],output="ratio")
    row=field_workflow_option(dict(graph=graph,resource_bindings={"target_grid":selected["e-target.nc"]}),
                              dict(id="modeled-native-median-not-station-truth",field_workflow_protocol=protocol))
    if fault:
        verify(scan,[row])
        assert not row["field_trial_passed"]
        message={"non_model":"actual median of original model-cell means",
                 "missing_child":"exact complete-cell median",
                 "different_bounds":"spatial bounds disagree"}[fault]
        assert message in row["field_trials"][-1]["failure"]["reason"]
        return
    final,report=_out(scan,row,verified=True)
    before=gauge.precip.values[:,0,0]; after=final.precip.values[:,0,0]
    present=np.isfinite(before)
    np.testing.assert_array_equal(after[present],before[present])
    np.testing.assert_allclose(after[~present],(1.73*exact)[~present])
    np.testing.assert_array_equal(final.time_bounds,gauge.time_bounds)
    assert final.precip.attrs["spatial_semantics"]=="point"
    note=next(x["outputs"]["field"]["metadata"]["report"] for x in report["trace"] if x["operation"]=="fusion.station_grid_ratio")
    assert note["training_pairs"]==366 and "modeled_median_support" in note["historical_replay"]


@pytest.mark.parametrize("downstream",["fusion.station_grid_monthly_ratio","fusion.station_grid_affine"])
@pytest.mark.parametrize("fault",[None,"history-different-CRS","forbidden-cell-mean"])
def test_real_projected_model_is_actually_warped_and_refit_on_matching_earlier_grid(tmp_path,downstream,fault):
    from pyproj import Transformer

    nt, nh=48,366
    site={"lat":[25.46],"lon":[-107.55]}
    center=Transformer.from_crs("EPSG:4326","EPSG:32613",always_xy=True).transform(site["lon"][0],site["lat"][0])
    xy={name:center[i]+np.arange(-2,3)*3100. for i,name in enumerate(("x","y"))}
    grid=_write(tmp_path,"a-native.nc","actual-utm-model","2023-01-29",nt,right=True)
    prior=_write(tmp_path,"c-prior-model.nc","actual-utm-model","2020-01-01",nh,right=True,
                 role="historical_simulation",link="actual-utm-model")
    def projected(ds):
        a=ds.precip
        out=ds.drop_dims(["lat","lon"]).assign_coords({
            name:(name,coords,{"standard_name":f"projection_{name}_coordinate","units":"m"})
            for name,coords in xy.items()})
        result=np.broadcast_to(a.values[:,0,0,None,None],(len(ds.time),5,5)).copy()
        mode="cell_mean" if fault=="forbidden-cell-mean" else "grid_estimate"
        out["precip"]=(("time","y","x"),result,{**a.attrs,"spatial_semantics":mode})
        return out.assign_attrs(crs="EPSG:32613",source_role="forecast")
    metric,metric_prior=map(projected,(grid,prior))
    if fault=="history-different-CRS":
        metric_prior.attrs["crs"]="EPSG:32612"
    instrument=_write(tmp_path,"b-gauge.nc","independent-observations","2023-01-29",nt,right=True,station=True,
                      station_id="independent-observations",role="observations",link="actual-utm-model",holes=(1,15,40)).assign_coords(**site)
    coef=1.71
    shift=2. if downstream.endswith("affine") else 0.
    actual_prior=(prior.precip.values[:,1,1]*coef+shift)[:,None,None]
    earlier_instrument=_write(tmp_path,"d-prior-gauge.nc","independent-observations","2020-01-01",nh,right=True,station=True,
                              station_id="independent-observations",role="training_reference",link="independent-observations",
                              values=actual_prior).assign_coords(**site)
    for name,ds in [("a-native.nc",metric),("b-gauge.nc",instrument),("c-prior-model.nc",metric_prior),("d-prior-gauge.nc",earlier_instrument)]:
        ds.to_netcdf(tmp_path/name)
    scan,_=Scanner().scan(tmp_path)
    ids={r["name"]:next(f"D{i}.F{j}" for j,item in enumerate(r["fields"],1) if item["name"]=="precip")
         for i,r in enumerate(scan["rows"],1)}
    proto=make_field_workflow_protocol(scan,{"fields":list(ids.values())},{},{})
    graph=dict(nodes=[dict(id="warp",algorithm="bridge.reproject_crs",parents=[ids["a-native.nc"]],
                           parameters={"target_crs":"EPSG:4326","resampling":"nearest"}),
                      dict(id="fit",algorithm=downstream,parents=["warp"],parameters={"sampling":"nearest"})],output="fit")
    row=field_workflow_option(dict(graph=graph),dict(id="genuine-projection-station-history",field_workflow_protocol=proto))
    if fault:
        verify(scan,[row])
        assert not row["field_trial_passed"]
        expected="same explicit CRS" if fault=="history-different-CRS" else "original intensive model estimates"
        assert expected in row["field_trials"][-1]["failure"]["reason"]
        return
    out,report=_out(scan,row,verified=True)
    old=instrument.precip.values[:,0,0];actual=out.precip.values[:,0,0]
    present=np.isfinite(old)
    np.testing.assert_array_equal(actual[present],old[present])
    np.testing.assert_allclose(actual[~present],(coef*grid.precip.values[:,1,1]+shift)[~present],rtol=1e-9)
    np.testing.assert_array_equal(out.time_bounds,instrument.time_bounds)
    fit=next(z["outputs"]["field"]["metadata"]["report"] for z in report["trace"] if z["operation"]==downstream)
    assert fit["training_pairs"]==366 and fit["historical_replay"]["verified_projected_support"]["native_crs"]=="EPSG:32613"
