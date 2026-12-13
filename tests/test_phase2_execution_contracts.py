import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.current_input import _masked_raster_inputs, validate_output
from ecodata.algorithms.platform_search import SearchInput, parse_inputs, platform_registry
from ecodata.algorithms.port_contracts import PortSpec, PortState, _grids_misaligned, port_compatible
from ecodata.algorithms.registered_graph import discover, validate
from ecodata.algorithms.registry import AlgorithmRegistry
from ecodata.core.schemas import EcoDataBundle
from ecodata.algorithms.contracts import AlgorithmContext


def field():
    return xr.Dataset(
        {"temperature": (("time", "lat", "lon"), np.arange(12.).reshape(3, 2, 2), {"units": "K"})},
        coords={"time": pd.date_range("2020-01-01", periods=3, freq="D"), "lat": [20., 21.], "lon": [100., 101.]},
        attrs={"source_id": "original", "crs": "EPSG:4326"},
    )


def test_reencoded_alias_is_masked_and_independent_source_remains_visible():
    original = field()
    alias = original.assign_attrs(source_id="reencoded")
    other = original.assign(temperature=original.temperature + 0.5).assign_attrs(source_id="independent")
    sources = [(0, "primary", original), (1, "background", alias), (2, "background", other)]
    inputs = [SearchInput(str(i)+".nc", role, ds.to_netcdf()) for i, role, ds in sources]
    mask = xr.zeros_like(original.temperature, dtype=bool)
    mask.values[1, 0, 0] = True
    masked, indices = _masked_raster_inputs(inputs, sources, 0, original, mask, "temperature")
    actual, _ = parse_inputs(masked)
    assert indices == [0, 1]
    assert np.isnan(actual[1][1].temperature.values[1, 0, 0])
    xr.testing.assert_equal(actual[2][1].temperature, other.temperature)


def test_discovery_looks_past_sixteen_bindings(monkeypatch):
    registry = AlgorithmRegistry()
    plugin = platform_registry().get("units.harmonize")
    registry.register(plugin)
    valid = field()
    invalid = valid.copy(deep=True)
    del invalid.temperature.attrs["units"]
    ctx = AlgorithmContext(variable="temperature", semantic_type="continuous", parameters={"target_unit": "K"},
                  sources=(EcoDataBundle(invalid),) * 16 + (EcoDataBundle(valid),))
    compat = plugin.compatibility
    def check(local):
        if local.sources[0].dataset is invalid:
            raise AttributeError("synthetic plugin failure for invalid source")
        return compat(local)
    monkeypatch.setattr(plugin, "compatibility", check)
    row = discover(registry, ctx)["algorithms"][0]
    assert row["root_eligible"]
    assert any(trial.get("failure_type") == "AttributeError" for trial in row["trials"])
    assert any(trial["parents"] == [16] and trial["eligible"] for trial in row["trials"])


def test_output_unit_cannot_validate_itself():
    original = field()
    actual = original.copy()
    actual.temperature.attrs["units"] = "degC"
    ctx = AlgorithmContext(variable="temperature", semantic_type="continuous", model_constraints={"unit": "K"},
                  sources=(EcoDataBundle(original),), target_lat=None, target_lon=None)
    with pytest.raises(ValueError, match="quality gate blocked"):
        validate_output(actual, ctx, {"unit": "K"})


def test_port_metadata_and_parameter_type_are_verified():
    original = field()
    shifted = original.assign_coords(lat=[21., 22.], time=pd.date_range("2020-01-01", periods=3, freq="h"))
    source, other = [PortState.from_dataset(ds, "temperature") for ds in (original, shifted)]
    assert _grids_misaligned(source, other)
    assert source.time_frequency != other.time_frequency
    assert not port_compatible(PortState(), PortSpec(name="input", requires_crs=True, requires_unit=True,
                                                     required_dims=("time",)))[0]
    graph = {"nodes": [{"id": "convert", "algorithm": "units.harmonize", "parents": ["source:0"],
                        "parameters": {"target_unit": 123}}], "output": "convert"}
    with pytest.raises(ValueError, match="Invalid parameter value"):
        validate(graph, platform_registry(), 1)


def test_desktop_exports_algorithm_boolean_metadata_without_changing_values():
    from io import BytesIO
    from ecodata.desktop.pair_processing import artifact

    original = field()
    original.attrs["graph_validated"] = True
    original.temperature.attrs["nonnegative_applied"] = np.bool_(True)
    (_, raw), report = artifact(original, "product.nc", "temperature")
    assert report["units"]["temperature"] == "K"
    with xr.open_dataset(BytesIO(raw)) as restored:
        xr.testing.assert_allclose(original.temperature, restored.temperature)
        assert restored.attrs["graph_validated"] == "True"
        assert restored.temperature.attrs["nonnegative_applied"] == "True"
    assert original.attrs["graph_validated"] is True


def test_station_interpolation_uses_distinct_source_and_target_crs():
    from pyproj import Transformer
    from ecodata.algorithms.registered_graph import execute_field_graph

    longitude = np.array([-91.0, -90.0])
    latitude = np.array([36.0, 37.0])
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True).transform(longitude, latitude)
    geometry = xr.Dataset(coords={"lat": y, "lon": x}, attrs={"crs": "EPSG:3857"})
    expected = np.array([[1., 3.], [7., 11.]])
    obs = pd.DataFrame({"longitude": np.tile(longitude, 2), "latitude": np.repeat(latitude, 2),
                        "value": expected.ravel(), "split": "train", "unit": "K"})
    ctx = AlgorithmContext((EcoDataBundle(geometry),), "temperature", "continuous", observations=obs,
                           parameters={"observation_crs": "EPSG:4326"}, model_constraints={"unit": "K"})
    graph = {"nodes": [{"id": "estimate", "algorithm": "fusion.idw", "parents": ["source:0"]}],
             "output": "estimate"}
    output, _ = execute_field_graph(graph, platform_registry(), ctx)
    np.testing.assert_allclose(output.temperature, expected)
    np.testing.assert_array_equal(output.lat, y)
    np.testing.assert_array_equal(output.lon, x)


@pytest.mark.parametrize("reference_parent", [False, True])
def test_reprojection_keeps_nonspatial_layers(reference_parent):
    from pyproj import Transformer
    from ecodata.algorithms.registered_graph import execute_field_graph

    lon = np.linspace(-92., -90., 6)
    lat = np.linspace(35., 37., 6)
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True).transform(lon, lat)
    y = np.linspace(y.min(), y.max(), len(y))
    values = np.stack([np.full((6, 6), 1.), np.full((6, 6), 8.)])
    source = xr.Dataset({"temperature": (("z", "lat", "lon"), values, {"units": "K"})},
                        coords={"z": [100, 200], "lat": y, "lon": x}, attrs={"crs": "EPSG:3857"})
    parents = ["source:0", "source:1"] if reference_parent else ["source:0"]
    other = source.assign_coords(lat=lat, lon=lon).assign_attrs(crs="EPSG:4326")
    sources = (EcoDataBundle(source), EcoDataBundle(other)) if reference_parent else (EcoDataBundle(source),)
    ctx = AlgorithmContext(sources, "temperature", "continuous")
    graph = {"nodes": [{"id": "warp", "algorithm": "bridge.reproject_crs", "parents": parents,
                        "parameters": {"target_crs": "EPSG:4326"}}], "output": "warp"}
    result, _ = execute_field_graph(graph, platform_registry(), ctx)
    np.testing.assert_array_equal(result.z, source.z)
    assert result.temperature.dims == ("z", "lat", "lon")
    for level, value in zip(result.z, (1., 8.)):
        plane = result.temperature.sel(z=level).values
        assert np.isfinite(plane).any()
        np.testing.assert_allclose(plane[np.isfinite(plane)], value)


def test_station_timeout_reports_deadline_and_stops_worker():
    from ecodata.algorithms.spatial_registry_binding import execute

    plugin = platform_registry().get("station.metpy_linear")
    points = np.asarray([[0., 0.], [1., 0.], [0., 1.]])
    with pytest.raises(ValueError, match="exceeded declared .* deadline; worker stopped"):
        execute(plugin, np.asarray([1., 2., 3.]), {"allxy": points, "sxy": points}, {}, timeout=0.001)


def test_normalized_csv_uses_netcdf_reader_and_keeps_original_identity():
    original = SearchInput("station.csv", "background", b"")
    dataset = field()
    normalized = original.with_netcdf(dataset.to_netcdf())
    (role, parsed), = parse_inputs([normalized])[0]
    audit = parse_inputs([normalized])[1][0]
    assert role == "background"
    assert audit["source_filename"] == "station.csv" and audit["prepared_netcdf"]
    assert parsed.attrs["source_id"] == dataset.attrs["source_id"]
    xr.testing.assert_allclose(dataset.temperature, parsed.temperature)


@pytest.mark.parametrize("algorithm", ["fusion.station_grid_affine", "fusion.station_grid_ratio",
                                      "fusion.station_grid_monthly_ratio"])
def test_station_grid_rejects_missing_parent_field_before_parameter_trial(algorithm):
    registry = platform_registry()
    plugin = registry.get(algorithm)
    original = field()
    ctx = AlgorithmContext((EcoDataBundle(original), EcoDataBundle(original.rename(temperature="landuse"))),
        "temperature", "continuous", parameters={"allow_training": True}, model_constraints={"nonnegative": True})
    assert plugin.parameter_proposals(ctx, np.random.default_rng(0)) == []
    result = plugin.compatibility(ctx)
    assert not result.eligible and "missing requested field temperature" in result.reasons[0]
