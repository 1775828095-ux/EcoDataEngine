"""Do not inflate one station into a raster, even if it uses two singleton axes."""
from dataclasses import replace

import numpy as np
import pytest

from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle

from test_workflow_station_series import VAR, algorithm_context, dataset, graph

METHODS = ("spatial.regrid.nearest", "spatial.regrid.bilinear")
A = "reconstruction.daily_nearest"


@pytest.mark.parametrize("method", METHODS)
def test_day_nearest_remains_station_and_fails_cleanly_for_raster(method):
    source = dataset("D", 7, daily=True, station=True, missing=(3,))
    ctx = algorithm_context(source)
    pipe = UnifiedAlgorithmPipeline(platform_registry())
    a = pipe.run_graph(ctx, dict(nodes=[dict(id="a",algorithm=A,parents=["source:0"],parameters={})],
                                 output="a"), allow_method_replanning=False).data.dataset
    assert a[VAR+"__recovered"].sel(time=a.time.values[3]).item()==1
    assert a[VAR].attrs['spatial_semantics']=='point'
    with pytest.raises(ValueError,match="single located station is not a raster"):
        pipe.run_graph(ctx,graph(A,method),allow_method_replanning=False)
    assert a[VAR+"__recovered"].sum().item()==1


@pytest.mark.parametrize("support",["point","point_estimate"])
@pytest.mark.parametrize("method", METHODS)
def test_dataset_level_single_point_declaration_and_nonzero_target_area(support,method):
    source = dataset("D", 7, daily=True, station=True).assign_attrs(spatial_semantics=support)
    source[VAR].attrs.pop("spatial_semantics")
    ctx=algorithm_context(source)
    with pytest.raises(ValueError,match="single located station is not a raster"):
        UnifiedAlgorithmPipeline(platform_registry()).run_graph(ctx,
            dict(nodes=[dict(id="b",algorithm=method,parents=["source:0"],parameters={})],output="b"),
            allow_method_replanning=False)


@pytest.mark.parametrize("method", METHODS)
def test_actual_raster_interpolation_retains_real_daily_coordinates(method):
    source = dataset("D", 7, daily=True)
    ctx=algorithm_context(source)
    plan=dict(nodes=[dict(id="b",algorithm=method,parents=["source:0"],parameters={})],output="b")
    actual=UnifiedAlgorithmPipeline(platform_registry()).run_graph(ctx,plan,allow_method_replanning=False).data.dataset
    expected=source[VAR].interp(lat=list(ctx.target_lat),lon=list(ctx.target_lon),
                                method="nearest" if method.endswith("nearest") else "linear")
    np.testing.assert_allclose(actual[VAR],expected)
    assert actual.time_bounds.equals(source.time_bounds)
