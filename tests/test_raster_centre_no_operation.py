"""Actual registered operators and nonidentity controls for the seven same-grid directions."""
from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.registered_graph import execute_field_graph
from ecodata.core.schemas import EcoDataBundle


@pytest.fixture(scope="module")
def registry():
    return platform_registry()


def context():
    lat = 30 + np.arange(6) * .25
    lon = 110 + np.arange(6) * .25
    yy, xx = np.meshgrid(lat - lat[0], lon - lon[0], indexing="ij")
    field = 280 + .17 * yy + .42 * xx + yy * xx + .35 * xx ** 2
    attrs = dict(units="K", physical_variable="air_temperature", physical_definition="air temperature",
                 spatial_semantics="cell_mean", temporal_semantics="instantaneous", data_kind="continuous")
    raster = xr.Dataset(
        {"temperature": (("lat", "lon"), field, attrs)},
        coords={"lat": lat, "lon": lon}, attrs={"crs": "EPSG:4326", "source_id": "native-tile"},
    )
    return AlgorithmContext(
        (EcoDataBundle(raster),), "temperature", "continuous", tuple(lat[::2] + .125),
        tuple(lon[::2] + .125), model_constraints={"unit": "K", "output_unit": "K"},
    )


def graph(*algorithms):
    inputs = ["source:0", *(f"n{i}" for i in range(len(algorithms)))]
    return dict(nodes=[dict(id=inputs[i + 1], algorithm=aid, parents=[inputs[i]], parameters={})
                       for i, aid in enumerate(algorithms)], output=inputs[-1])


@pytest.mark.parametrize("a,b", [
    pytest.param("spatial.xarray_median", "raster_task.station.pykrige_ordinary", id="88"),
    pytest.param("spatial.regrid.bilinear", "raster_task.station.pykrige_ordinary", id="89"),
    pytest.param("spatial.regrid.nearest", "raster_task.fusion.idw", id="92"),
    pytest.param("raster_task.spatial.xarray_cubic", "raster_task.station.metpy_linear", id="94"),
    pytest.param("spatial.xarray_mean", "raster_task.station.pykrige_ordinary", id="97"),
    pytest.param("raster_task.station.pykrige_ordinary", "raster_task.station.metpy_linear", id="99"),
    pytest.param("spatial.regrid.bilinear", "raster_task.fusion.idw", id="100"),
])
def test_exact_no_new_information_reuses_neither_model_nor_new_product(registry, monkeypatch, a, b):
    c = context()
    parent, trace = execute_field_graph(graph(a), registry, c, auto_bridge=False)
    assert trace[-1]["operation"] == a and trace[-1]["status"] == "PASS"
    assert np.isfinite(parent.temperature).all()
    assert tuple(parent.lat.values) == c.target_lat and tuple(parent.lon.values) == c.target_lon

    plugin = registry.get(b)
    b_context = replace(c, sources=(EcoDataBundle(parent),))
    proof = plugin.no_operation(b_context)
    assert proof and proof["executed"] is False and proof["preserved_source_index"] == 0
    assert proof["spatial_semantics"] == parent.temperature.attrs["spatial_semantics"]
    witness = []
    original_check = plugin.no_operation

    def capture(checked):
        witness.append(checked.sources[0].dataset)
        return original_check(checked)

    def fail_if_called(_):
        pytest.fail("The second numerical operator must not be run on its existing complete grid")

    # A can share the same kernel used by another adapter; spy on the B adapter.
    monkeypatch.setattr(plugin, "no_operation", capture)
    monkeypatch.setattr(plugin, "run", fail_if_called)
    with pytest.raises(DAGError) as error:
        execute_field_graph(graph(a, b), registry, c, auto_bridge=True)
    assert error.value.details["kind"] == "no_new_information", str(error.value)
    assert error.value.details["step"] == "n1"
    assert error.value.details["algorithm"] == b
    assert error.value.details["retained_input"] == 0
    assert json.loads(json.dumps(error.value.details["no_operation"])) == proof
    actual, = witness
    xr.testing.assert_identical(actual, parent)
    assert any(row["operation"] == a and row["status"] == "PASS" for row in error.value.trace)
    assert error.value.trace[-1]["operation"] == b
    assert error.value.trace[-1]["status"] == "SKIPPED_NO_NEW_INFORMATION"
    assert error.value.trace[-1]["executed"] is False and "outputs" not in error.value.trace[-1]


@pytest.mark.parametrize("b", [
    "raster_task.station.pykrige_ordinary", "raster_task.station.metpy_linear", "raster_task.fusion.idw",
])
def test_different_grid_runs_real_kernel_and_produces_finite_target(registry, b):
    c = context()
    assert not registry.get(b).no_operation(c)
    output, trace = execute_field_graph(graph(b), registry, c, auto_bridge=False)
    assert trace[-1]["operation"] == b and trace[-1]["status"] == "PASS"
    assert trace[-1]["outputs"]["field"]["metadata"]["report"]["upstream"] == b.removeprefix("raster_task.")
    assert np.isfinite(output.temperature).all()
    assert tuple(output.lat.values) == c.target_lat and tuple(output.lon.values) == c.target_lon


def test_unverifiable_same_grid_is_not_a_certified_identity(registry):
    c = context()
    ds = c.sources[0].dataset
    c = replace(c, target_lat=tuple(ds.lat.values), target_lon=tuple(ds.lon.values))
    plugin = registry.get("raster_task.fusion.idw")
    assert plugin.no_operation(c)["status"] == "SKIPPED_NO_NEW_INFORMATION"
    with pytest.raises(ValueError, match="no new information"):
        plugin.run(c)

    assert plugin.no_operation(replace(c, target_lat=(np.nextafter(c.target_lat[0], 400), *c.target_lat[1:]))) is None
    assert plugin.no_operation(replace(c, parameters={"target_crs": "EPSG:3857"})) is None
    assert plugin.no_operation(replace(c, parameters={"target_unit": "degC"})) is None
    assert plugin.no_operation(replace(c, parameters={"target_physical_variable": "relative_humidity"})) is None
    assert plugin.no_operation(replace(c, parameters={"target_times": ["2026-01-01"]})) is None
    assert plugin.no_operation(replace(c, parameters={"target_spatial_semantics": "cell_total"})) is None
    assert plugin.no_operation(replace(c, parameters={"require_uncertainty": True})) is None
    assert plugin.no_operation(replace(c, parameters={"paired_target": True})) is None
    assert plugin.no_operation(replace(c, observations=pd.DataFrame({"value": [9]}))) is None
    assert plugin.no_operation(replace(c, auxiliaries=(xr.Dataset({"other": 123}),))) is None
    assert plugin.no_operation(replace(c, sources=(*c.sources, *c.sources))) is None

    grid = xr.Dataset(coords={"lat": ds.lat.copy(deep=True), "lon": ds.lon.copy(deep=True)},
                      attrs={"crs": "EPSG:4326"})
    assert plugin.no_operation(replace(c, parameters={"target_grid": grid}))
    grid.lat.attrs.update(bounds="lat_bounds")
    grid["lat_bounds"] = (("lat", "vertex"), np.stack([ds.lat.values - .1, ds.lat.values + .1], axis=1))
    assert plugin.no_operation(replace(c, parameters={"target_grid": grid})) is None

    invalid = [
        ds.assign_attrs(crs="EPSG:3857"),
        ds.assign_coords(lat=np.arange(180, 186)),
        ds.assign_coords(lon=[110, 110.25, 110.25, 110.75, 111, 111.25]),
        ds.assign_coords(lat=[30, 30.5, 30.25, 30.75, 31, 31.25]),
        ds.drop_vars("lat"),
        ds.expand_dims(time=[pd.Timestamp("2026-01-01")]),
        ds.assign(temperature=ds.temperature.assign_attrs(units="degC")),
        ds.assign(temperature=ds.temperature.assign_attrs(spatial_semantics="point")),
        ds.assign(temperature=ds.temperature.assign_attrs(physical_variable="unknown")),
        ds.assign(temperature=ds.temperature.assign_attrs(_FillValue=280.0)),
        ds.assign(qc_flag=(("lat", "lon"), np.full(ds.temperature.shape, "INVALID"))),
        ds.assign(temperature=ds.temperature.where(ds.temperature.lat != 30)),
    ]
    for rejected in invalid:
        changed = replace(c, sources=(EcoDataBundle(rejected),),
                          target_lat=tuple(rejected.lat.values), target_lon=tuple(rejected.lon.values))
        assert plugin.no_operation(changed) is None

    with pytest.raises(DAGError, match="verified UTC instant") as error:
        execute_field_graph(graph(plugin.spec.id), registry,
                            replace(c, sources=(EcoDataBundle(invalid[5]),)), auto_bridge=False)
    assert error.value.details["kind"] == "input_contract"
    with pytest.raises(DAGError, match="Explicit WGS84") as error:
        execute_field_graph(graph(plugin.spec.id), registry,
                            replace(c, sources=(EcoDataBundle(invalid[0]),)), auto_bridge=False)
    assert error.value.details["kind"] == "input_contract"
