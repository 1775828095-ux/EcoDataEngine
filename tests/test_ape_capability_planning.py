"""Exercise ordinary kernels through the APE runtime and field executor."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.ape_capabilities import capability_inventory, complete_daily_periods
from ecodata.algorithms.ape_planner import plan_operations
from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.registered_graph import execute_field_graph
from ecodata.core.schemas import EcoDataBundle


def test_ape_selects_alternate_kernels_and_respects_dependencies():
    steps = {0: [
        {"algorithm": "aux", "parameters": {}},
        {"algorithm": "original", "parameters": {}},
    ]}
    alternate = {"algorithm": "ordinary", "parameters": {}}
    paths = plan_operations(steps, {"original": [{0: [alternate]}]})
    assert {tuple(step["algorithm"] for step in route[0]) for route in paths} == {
        ("aux", "original"), ("aux", "ordinary"),
    }


def test_calendar_requires_complete_explicit_leap_month():
    times = pd.date_range("2024-02-01", "2024-02-29")
    data = xr.Dataset({"p": ("time", np.ones(len(times)))}, coords={"time": times})
    data["time_bounds"] = (("time", "bounds"), np.stack(
        [times.values, (times + pd.Timedelta(days=1)).values], axis=1))
    starts, ends, counts = complete_daily_periods(data, data.p, "MS")
    assert starts[0] == pd.Timestamp("2024-02-01") and ends[0] == pd.Timestamp("2024-03-01")
    assert counts.tolist() == [29]
    incomplete = data.isel(time=slice(1, None))
    with pytest.raises(ValueError, match="cover every requested period"):
        complete_daily_periods(incomplete, incomplete.p, "MS")


def _field(values, axes, source_id, crs):
    metadata = dict(units="K", data_kind="continuous", physical_variable="air_temperature",
                    spatial_semantics="cell_mean", temporal_semantics="state")
    return xr.Dataset({"temperature": (tuple(axes), values, metadata)}, coords=axes,
                      attrs={"crs": crs, "source_id": source_id})


def _compose(left, right, **options):
    registry = platform_registry()
    graph = {"nodes": [
        {"id": "a", "algorithm": "units.harmonize", "parents": ["source:0"],
         "parameters": {"target_unit": "K"}},
        {"id": "b", "algorithm": "fusion.primary_weighted_mean", "parents": ["a", "source:1"],
         "parameters": {"primary_index": 0, "primary_share": .75}},
    ], "output": "b"}
    context = AlgorithmContext(tuple(map(EcoDataBundle, (left, right))), "temperature", "continuous",
                               model_constraints={"unit": "K"}, **options)
    result, trace = execute_field_graph(graph, registry, context, auto_bridge=True)
    assert trace[-1]["connection"]["planner"] == "APE"
    return result, [node["operation"] for node in trace]


def test_ape_executes_equal_area_mean_before_fusion():
    fine = np.arange(16, dtype=float).reshape(4, 4) + 270
    coarse = np.array([[272.5, 274.5], [280.5, 282.5]])
    left = _field(fine, {"lat": [.5, 1.5, 2.5, 3.5], "lon": [.5, 1.5, 2.5, 3.5]}, "fine", "EPSG:6933")
    right = _field(coarse, {"lat": [1., 3.], "lon": [1., 3.]}, "coarse", "EPSG:6933")
    result, operations = _compose(left, right, target_lat=(1., 3.), target_lon=(1., 3.),
                                  parameters={"spatial_statistic": "mean"})
    assert "spatial.xarray_mean" in operations
    np.testing.assert_allclose(result.temperature, coarse)


def test_ape_executes_declared_pressure_interpolation():
    axes = {"level": [1000., 800., 600.], "lat": [10., 11.], "lon": [20., 21.]}
    left = _field(np.broadcast_to(np.array([290., 280., 270.])[:, None, None], (3, 2, 2)), axes, "input", "EPSG:4326")
    expected = np.broadcast_to(np.array([285., 275.])[:, None, None], (2, 2, 2))
    right = _field(expected, {**axes, "level": [900., 700.]}, "target", "EPSG:4326")
    for ds in (left, right):
        ds.level.attrs.update(units="hPa", standard_name="air_pressure")
    result, operations = _compose(left, right, parameters={"target_levels": [900., 700.]})
    assert "vertical.metpy" in operations
    np.testing.assert_allclose(result.temperature, expected)


def test_public_router_uses_ape_for_pressure_levels_without_a_legacy_bridge_hint():
    from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
    from ecodata.algorithms.registered_graph import discover
    from ecodata.algorithms.router import AlgorithmSelector

    region = {"lat": [10., 11.], "lon": [20., 21.]}
    values = np.broadcast_to(np.array([290., 280., 270.])[:, None, None], (3, 2, 2))
    expected = np.broadcast_to(np.array([285., 275.])[:, None, None], (2, 2, 2))
    coarse = _field(values, {"level": [1000., 800., 600.], **region}, "coarse", "EPSG:4326")
    target = _field(expected, {"level": [900., 700.], **region}, "target", "EPSG:4326")
    for ds in (coarse, target):
        ds.level.attrs.update(units="hPa", standard_name="air_pressure")
    ctx = AlgorithmContext(tuple(map(EcoDataBundle, (coarse, target))), "temperature", "continuous",
                           parameters=dict(target_levels=[900., 700.], primary_index=0, primary_share=.75),
                           model_constraints={"unit": "K"})
    registry = platform_registry()
    row = next(r for r in discover(registry, ctx)["algorithms"] if r["id"] == "fusion.primary_weighted_mean")
    assert not row.get("suggested_bridges")
    plan = next(p for p in AlgorithmSelector(registry).recommend(ctx)
                if p.steps == ("vertical.metpy", "fusion.primary_weighted_mean"))
    assert plan.graph["nodes"][0]["parents"] == ["source:0"]
    result = UnifiedAlgorithmPipeline(registry).run(ctx, plan)
    np.testing.assert_allclose(result.data.dataset.temperature, expected)
    assert result.report["connection"]["status"] == "QUALITY_ACCEPTED"


def test_inventory_covers_runtime_catalogue_and_separates_admission():
    registry = platform_registry()
    items = {row["algorithm"]: row for row in capability_inventory(registry)}
    assert set(items) == {spec.id for spec in registry.specs()}
    assert items["temporal.xclim_statistics"]["ape_registered"]
    assert items["bridge.select_time"]["capability"] == "auxiliary"
    assert any(row["executable"] and not row["ape_registered"] for row in items.values())
