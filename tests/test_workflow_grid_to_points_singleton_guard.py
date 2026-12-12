"""Grid sampling must not reinterpret an actual single station as a raster."""
from dataclasses import replace

import numpy as np
import pytest

from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle

from test_workflow_station_series import LOCATION, VAR, algorithm_context, dataset

RECON = "reconstruction.daily_linear"
SAMPLE = "bridge.grid_to_points"


def graph(a, b=None, method="nearest", *, direct_sample=False):
    nodes = [dict(id="a", algorithm=a,
                  parents=["source:0", "source:1"] if direct_sample else ["source:0"],
                  parameters={"method": method} if direct_sample else {})]
    if b:
        nodes.append(dict(id="b", algorithm=b, parents=["a", "source:1"], parameters={"method": method}))
    return dict(nodes=nodes, output=nodes[-1]["id"])


@pytest.mark.parametrize("method", ["nearest", "linear"])
def test_daily_reconstruction_keeps_single_station_support_and_cannot_be_grid_sampled(method):
    source = dataset("D", 7, daily=True, station=True, missing=(3,)).assign_attrs(source_role="model_estimate")
    geometry = dataset("D", 7, daily=True, station=True, measured=True)
    point_context = algorithm_context(source)
    pipe = UnifiedAlgorithmPipeline(platform_registry())
    a = pipe.run_graph(point_context, graph(RECON), allow_method_replanning=False).data
    assert a.dataset[VAR+"__recovered"].isel(time=3).item() == 1
    assert a.dataset[VAR].attrs["spatial_semantics"] == "point"
    ctx = replace(point_context, sources=(EcoDataBundle(source), EcoDataBundle(geometry)))
    with pytest.raises(ValueError, match="single located station is not a raster"):
        pipe.run_graph(ctx, graph(RECON, SAMPLE, method=method), allow_method_replanning=False)
    assert a.dataset[VAR+"__recovered"].sum().item() == 1


@pytest.mark.parametrize("support", ["point", "point_estimate"])
def test_effective_singleton_point_support_cannot_be_sampled_as_raster(support):
    source = dataset("D", 5, daily=True, station=True).assign_attrs(spatial_semantics=support)
    source[VAR].attrs.pop("spatial_semantics")  # effective dataset-level declaration
    geometry = dataset("D", 5, daily=True, station=True, measured=True)
    ctx = replace(algorithm_context(source), sources=(EcoDataBundle(source), EcoDataBundle(geometry)))
    with pytest.raises(ValueError, match="single located station is not a raster"):
        UnifiedAlgorithmPipeline(platform_registry()).run_graph(ctx, graph(SAMPLE, direct_sample=True),
                                                                allow_method_replanning=False)


@pytest.mark.parametrize("one_cell", [False, True])
def test_actual_raster_sampling_remains_supported_including_a_proven_single_cell(one_cell):
    source = dataset("D", 7, daily=True)
    geometry = dataset("D", 7, daily=True, station=True, measured=True)
    if one_cell:
        source = source.sel(lat=[LOCATION[0]], lon=[LOCATION[1]], method="nearest").copy()
        source[VAR].attrs["spatial_semantics"] = "cell_mean"
    ctx = replace(algorithm_context(source), sources=(EcoDataBundle(source), EcoDataBundle(geometry)))
    actual = UnifiedAlgorithmPipeline(platform_registry()).run_graph(ctx, graph(SAMPLE, direct_sample=True),
                                                                     allow_method_replanning=False).data.dataset
    assert actual[VAR].dims == ("time", "point")
    expected = source[VAR].sel(lat=LOCATION[0], lon=LOCATION[1], method="nearest").values
    np.testing.assert_allclose(actual[VAR].values[:,0], expected)
