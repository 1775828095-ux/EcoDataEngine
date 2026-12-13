"""Regress the raw-input scope and bridge-as-consumer planning."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.exceptions import ValidationError
from ecodata.core.schemas import EcoDataBundle

META = {"units": "mm", "physical_variable": "precipitation_amount", "spatial_semantics": "point_estimate",
        "temporal_semantics": "interval_total", "data_kind": "continuous"}


def test_two_time_series_do_not_require_spatial_coordinates():
    dates = pd.date_range("2024-01-01", periods=3)
    primary = xr.Dataset({"p": ("time", [1., np.nan, 3.], META)}, coords={"time": dates})
    reference = xr.Dataset({"p": ("time", [1., 2., 3.], META)}, coords={"time": dates})
    ctx = AlgorithmContext(tuple(map(EcoDataBundle, (primary, reference))), "p", "continuous",
                           model_constraints={"unit": "mm"})
    graph = dict(nodes=[dict(id="fill", algorithm="fusion.series_missing_fallback",
                             parents=["source:0", "source:1"], parameters={"primary_index": 0})], output="fill")
    target = UnifiedAlgorithmPipeline(platform_registry()).compose(ctx, graph)
    np.testing.assert_array_equal(target.data.dataset.p, reference.p)
    assert not any(check["id"].startswith("spatial.") for check in target.report["quality_control"]["input"]["checks"])


def test_a_real_spatial_request_still_requires_spatial_coordinates():
    time = pd.date_range("2024-01-01", periods=3)
    series = xr.Dataset({"p": ("time", [1., 2., 3.], META)}, coords={"time": time})
    ctx = AlgorithmContext((EcoDataBundle(series),), "p", "continuous", target_lat=(1., 2.), target_lon=(3., 4.))
    with pytest.raises(ValidationError, match="空间坐标"):
        UnifiedAlgorithmPipeline(platform_registry()).compose(ctx, [("units.harmonize", {"target_unit": "mm"})])


def test_ape_can_prepare_inputs_for_a_bridge_endpoint():
    latitude, longitude = [31., 32.], [-103., -102.]
    raw = xr.Dataset({"p": (("lat", "lon"), [[1., 2.], [3., 4.]], dict(META, spatial_semantics="cell_mean"))},
                     coords={"lat": latitude, "lon": longitude}, attrs={"crs": "EPSG:4326"})
    ctx = AlgorithmContext((EcoDataBundle(raw),), "p", "continuous", target_lat=tuple(latitude),
                           target_lon=tuple(longitude), model_constraints={"unit": "mm"},
                           parameters={"points_lat": [31., 31., 32., 32.], "points_lon": [-103., -102., -103., -102.]})
    graph = dict(nodes=[
        dict(id="a", algorithm="units.harmonize", parents=["source:0"], parameters={"target_unit": "mm"}),
        dict(id="b", algorithm="bridge.points_to_grid", parents=["a"], parameters={})], output="b")
    pipeline = UnifiedAlgorithmPipeline(platform_registry())
    result = pipeline.compose(ctx, graph)
    np.testing.assert_array_equal(result.data.dataset.p, raw.p)
    assert result.report["connection"]["planner"] == "APE"
    steps = result.report["trace"][-1]["adaptation"]["selected_path"][0]["steps"]
    assert [step["algorithm"] for step in steps] == ["bridge.grid_to_points"]
    assert result.data.dataset.p.attrs["spatial_semantics"] == "grid_estimate"
    with pytest.raises(DAGError, match="Point source"):
        pipeline.compose(replace(ctx, parameters={}), graph)