"""Actual upstream regrid, earlier independent observations, and xsdba refit."""
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.platform_search import platform_registry
from ecodata.desktop import field_workflows
from ecodata.desktop.scan import inventory


VAR = "temperature"


def cube(day, lat, lon, *, amount=0, rows=32, identity="app-grid", role=None, for_id=None):
    time = pd.date_range(day, periods=rows, freq="D")
    values = 282 + np.arange(len(time))[:, None, None] * .1 + np.asarray(lat)[None, :, None] * .22 + np.asarray(lon)[None, None, :] * .08
    field = (("time", "lat", "lon"), values + amount, dict(
        units="K", physical_variable="air_temperature", physical_definition="daily thermal field",
        temporal_semantics="instantaneous", spatial_semantics="grid_estimate", data_kind="continuous",
        time_basis="UTC"))
    attrs = dict(source_id=identity, crs="EPSG:4326", time_basis="UTC")
    if role is not None:
        attrs.update(split="train", ecodata_resource_role=role, ecodata_resource_for=for_id or "app-grid",
                     ecodata_resource_variable=VAR)
        if role == "training_reference":
            attrs["ecodata_resource_provenance"] = "measured"
    ds = xr.Dataset({VAR: field}, coords=dict(time=time, lat=np.asarray(lat), lon=np.asarray(lon)), attrs=attrs)
    ds.time.attrs["standard_name"] = "time"
    return ds


def fixture(folder, *, history_start="2024-01-01", pretend_reference=False, history_shift=0.):
    lat = np.linspace(30, 31, 5)
    lon = np.linspace(110, 111, 5)
    coarse_lat, coarse_lon = lat[1:4], lon[1:4]
    app = cube("2025-01-01", lat, lon)
    history = cube(history_start, lat, lon, role="historical_simulation", amount=history_shift)
    reference = cube(history_start, coarse_lat, coarse_lon, amount=2.,
                     role="training_reference", identity="app-grid" if pretend_reference else "training-observatory")
    rows = []
    fields = []
    for i, (name, ds) in enumerate(zip(("application", "history", "measured"), (app, history, reference)), 1):
        path = folder / f"{name}.nc"
        ds.to_netcdf(path)
        rows.append(dict(format="NetCDF", ref=(str(path), None, None, None), bytes=path.stat().st_size,
                    time_coverage=(pd.Timestamp(ds.time.values[0]).timestamp(),
                                   pd.Timestamp(ds.time.values[-1]).timestamp(), 0, "gregorian"),
                    metadata=dict(ds.attrs), fields=[dict(name=VAR, unit="K")]))
        fields.append(dict(id=f"source:{i-1}", field_id=f"D{i}.F1", variable=VAR))
    scan = dict(path=folder, rows=rows, signature=tuple(inventory(folder)))
    row = dict(task="validated-history-replay", scope=dict(variable=VAR), field_workflow=True,
               graph=dict(nodes=[
                   dict(id="upstream", algorithm="spatial.regrid.bilinear", parents=["source:0"], parameters={}),
                   dict(id="quantify", algorithm="bias.xsdba_scaling", parents=["upstream"],
                        parameters=dict(replay_training_prefix=True, adjustment_kind="+"))], output="quantify"),
               field_bindings=fields, resource_bindings=dict(target_grid="D3.F1", historical_simulation="D2.F1",
                                                            training_reference="D3.F1"))
    return scan, row, app.sel(lat=coarse_lat, lon=coarse_lon)


@pytest.mark.parametrize("history_shift", [0., .75])
def test_desktop_refits_with_the_same_upstream_regrid_and_actual_prior_values(tmp_path, history_shift):
    if platform_registry().get("bias.xsdba_scaling").spec.status != "available":
        pytest.skip("Installed xsdba is needed for actual fitting")
    scan, row, expected = fixture(tmp_path, history_shift=history_shift)
    field_workflows.verify(scan, [row])
    assert row["field_trial_passed"], row["field_trials"]
    result = field_workflows.selected_result(scan, row)
    report = result["original_report"][0]
    evidence = report["resources"]["prior_graph_replay"]
    assert evidence["operations"] == ["spatial.regrid.bilinear"]
    assert not evidence["used_application_values_for_fitting"]
    assert evidence["training_end"] < evidence["original_application_start"]
    assert evidence["historical_source_id"] == "app-grid"
    assert evidence["observed_source_id"] == "training-observatory"
    assert evidence["training_records"] == 32
    file, = result["files"]
    with xr.open_dataset(BytesIO(file[1])) as actual:
        xr.testing.assert_allclose(actual[VAR], expected[VAR] + (2. - history_shift), rtol=1e-8)
        assert actual.attrs["bias_adjustment_applied"] == "bias.xsdba_scaling"


@pytest.mark.parametrize("options, message", [
    ({"history_start": "2025-01-25"}, "must end before"),
    ({"pretend_reference": True}, "independent source_id"),
])
def test_desktop_rejects_provenance_and_application_overlap(tmp_path, options, message):
    scan, row, _ = fixture(tmp_path, **options)
    field_workflows.verify(scan, [row])
    assert not row["field_trial_passed"]
    assert message in row["description"]


def test_desktop_does_not_replay_an_unsupported_upstream_operator(tmp_path):
    scan, row, _ = fixture(tmp_path)
    row["graph"]["nodes"][0].update(algorithm="quality.robust_spike_mask", parameters={})
    field_workflows.verify(scan, [row])
    assert not row["field_trial_passed"]
    assert "deterministic single-source" in row["description"]


def test_replay_option_is_publicly_typed_only_for_approved_bias_nodes():
    from ecodata.algorithms.port_contracts import contract_for_spec
    registry = platform_registry()
    for name in ("bias.xsdba_scaling", "bias.xsdba_dqm", "bias.xsdba_eqm", "bias.xsdba_qdm", "bias.xsdba_extreme"):
        plugin = registry.get(name)
        assert contract_for_spec(plugin.spec, plugin).parameter_json_schema["properties"]["replay_training_prefix"]["type"] == "boolean"
    for name in ("bias.dynamic_regime",):
        plugin = registry.get(name)
        assert "replay_training_prefix" not in contract_for_spec(plugin.spec, plugin).parameter_domains


def test_desktop_never_changes_held_observation_geometry(tmp_path):
    scan, row, _ = fixture(tmp_path)
    # A now emits a 5x5 grid. The actual independent reference still measures
    # the independently declared 3x3 grid, so no calibration or fit is allowed.
    row["resource_bindings"]["target_grid"] = "D1.F1"
    field_workflows.verify(scan, [row])
    assert not row["field_trial_passed"]
    assert "support coordinates differ" in row["description"]


def test_temporal_linear_then_refit_recovers_gaps_in_both_independent_periods(tmp_path):
    if platform_registry().get("bias.xsdba_scaling").spec.status != "available":
        pytest.skip("Installed xsdba is needed for actual fitting")
    dates = [("2025-01-01", None, "app-grid"), ("2024-01-01", "historical_simulation", "app-grid"),
             ("2024-01-01", "training_reference", "retained-station-records")]
    rows = []
    for i, (start, role, identity) in enumerate(dates):
        ds = cube(start, [30.], [110.], amount=2. if i == 2 else 0., role=role, identity=identity)
        ds = ds.isel(lat=0, lon=0, drop=True).assign_attrs(entity_id="same-physical-station")
        ds[VAR].attrs["spatial_semantics"] = "point"
        if i == 0:
            expected = ds[VAR].values.copy() + 2.
            ds[VAR].values[5] = np.nan
        elif i == 1:
            ds[VAR].values[11] = np.nan
        path = tmp_path / f"series_{i}.nc"
        ds.to_netcdf(path)
        rows.append(dict(format="NetCDF", ref=(str(path), None, None, None), bytes=path.stat().st_size,
                    time_coverage=(pd.Timestamp(ds.time.values[0]).timestamp(),
                                   pd.Timestamp(ds.time.values[-1]).timestamp(), 0, "gregorian"),
                    metadata=dict(ds.attrs), fields=[dict(name=VAR, unit="K")]))
    scan = dict(path=tmp_path, rows=rows, signature=tuple(inventory(tmp_path)))
    row = dict(task="separate-hour-bias", scope=dict(variable=VAR), field_workflow=True,
               graph=dict(nodes=[
                   dict(id="upstream", algorithm="baseline.temporal_linear", parents=["source:0"], parameters={}),
                   dict(id="quantify", algorithm="bias.xsdba_scaling", parents=["upstream"],
                        parameters=dict(replay_training_prefix=True, adjustment_kind="+"))], output="quantify"),
               field_bindings=[dict(id=f"source:{i}", field_id=f"D{i+1}.F1", variable=VAR) for i in range(3)],
               resource_bindings=dict(historical_simulation="D2.F1", training_reference="D3.F1"))
    field_workflows.verify(scan, [row])
    assert row["field_trial_passed"], row["field_trials"]
    result = field_workflows.selected_result(scan, row)
    report = result["original_report"][0]
    assert report["resources"]["prior_graph_replay"]["operations"] == ["baseline.temporal_linear"]
    with xr.open_dataset(BytesIO(result["files"][0][1])) as actual:
        np.testing.assert_allclose(actual[VAR].values, expected, atol=1e-9)
