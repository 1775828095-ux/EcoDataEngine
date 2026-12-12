from dataclasses import replace
import json

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline, build_composition_graph
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.registered_graph import suggest_bridges
from ecodata.algorithms.router import AlgorithmPlan
from ecodata.core.schemas import EcoDataBundle


def _context():
    grid = xr.Dataset(
        {"temperature": (("lat", "lon"), np.full((6, 6), 12.0),
                         {"units": "degC", "physical_variable": "air_temperature",
                          "data_kind": "continuous", "spatial_semantics": "grid_estimate"}),
         "uncertainty": (("lat", "lon"), np.full((6, 6), 0.5), {"units": "degC"})},
        coords={"lat": np.linspace(30, 32, 6), "lon": np.linspace(110, 112, 6)},
        attrs={"crs": "EPSG:4326", "source_id": "first"})
    second = grid.copy(deep=True).assign_attrs(source_id="second")
    second.temperature.values[:] = 14.0
    return AlgorithmContext((EcoDataBundle(grid), EcoDataBundle(second)), "temperature", "continuous")


@pytest.mark.parametrize("entry", ["legacy_steps", "run_graph"])
def test_runtime_geometry_bridge_even_when_preflight_finds_no_difference(entry, monkeypatch):
    registry = platform_registry()
    pipeline = UnifiedAlgorithmPipeline(registry)
    context = _context()
    steps = ("quality.robust_spike_mask", "fusion.uncertainty_weighted")
    graph = build_composition_graph(registry, context, steps)
    assert not suggest_bridges(graph, registry, context)

    # A data-dependent upstream grid cannot be known from the input contracts.
    plugin = registry.get(steps[0])
    original = plugin.run
    calls = []

    def shift_output(step_context):
        result = original(step_context)
        calls.append(result.algorithm_id)
        data = result.data.dataset
        return replace(result, data=replace(result.data, dataset=data.assign_coords(lat=data.lat + 0.1)))

    monkeypatch.setattr(plugin, "run", shift_output)
    if entry == "legacy_steps":
        result = pipeline.run(context, AlgorithmPlan("chain", steps, 1, ("chosen",)))
        assert result.report["steps"][0]["report"]
        assert result.report["selection_reasons"] == ["chosen"]
    else:
        result = pipeline.run_graph(context, graph)
    assert calls == [steps[0]]
    operations = [row["algorithm"] for row in result.report["graph"]["nodes"]]
    assert operations == [steps[0], "bridge.reproject_crs", steps[1]]
    assert result.report["connection"]["status"] == "QUALITY_ACCEPTED"
    np.testing.assert_allclose(result.data.dataset.lat, context.sources[0].dataset.lat + 0.1)
    assert 12 < float(result.data.dataset.temperature.mean()) < 14


def test_explicit_graph_strict_execution_reports_unaligned_grids():
    registry = platform_registry()
    context = _context()
    second = context.sources[1].dataset
    shifted = replace(context.sources[1], dataset=second.assign_coords(lat=second.lat + 0.1))
    context = replace(context, sources=(context.sources[0], shifted))
    graph = build_composition_graph(registry, context, ["fusion.uncertainty_weighted"])
    with pytest.raises(ValueError):
        UnifiedAlgorithmPipeline(registry).run_graph(context, graph, auto_bridge=False)


def test_declared_fraction_output_reaches_continuous_downstream_and_quality_gate():
    classes = np.tile([1, 2, 1, 1], (4, 1))
    ds = xr.Dataset({"landuse": (("y", "x"), classes, {"units": "1", "data_kind": "categorical",
                                                        "spatial_semantics": "category"})},
                    coords={"y": [15., 45., 75., 105.], "x": [15., 45., 75., 105.]},
                    attrs={"crs": "EPSG:32650"})
    target = xr.Dataset(coords={"y": [30., 90.], "x": [30., 90.]})
    context = AlgorithmContext((EcoDataBundle(ds),), "landuse", "categorical", parameters={"target_grid": target})
    steps = ("spatial.xarray_fractions", "spatial.xarray_mean")
    result = UnifiedAlgorithmPipeline(platform_registry()).run(context, AlgorithmPlan("fractions", steps, 1, ()))
    assert result.report["quality"]["status"] == "PASS"
    assert [step["algorithm"] for step in result.report["steps"]] == list(steps)
    values = result.data.dataset.landuse
    np.testing.assert_allclose(values.sel(category=1), [[0.5, 1.], [0.5, 1.]])
    np.testing.assert_allclose(values.sum("category"), 1.)


def test_selected_unchanged_source_passes_graph_quality_checks():
    context = _context()
    graph = {"nodes": [], "output": "source:1"}
    result = UnifiedAlgorithmPipeline(platform_registry()).run(context, AlgorithmPlan("raw", (), 1, (), graph=graph))
    assert result.report["source_bindings"] == {"source:1": "source:0"}
    np.testing.assert_allclose(result.data.dataset.temperature, 14.0)


def test_autonomous_field_plans_before_requesting_alignment_dependent_parameters(tmp_path, monkeypatch):
    from ecodata.algorithms import platform_search as api
    from ecodata.algorithms.registry import AlgorithmRegistry

    registry = AlgorithmRegistry()
    platform = platform_registry()
    for op in ("fusion.primary_weighted_mean", "bridge.reproject_crs"):
        registry.register(platform.get(op))
    monkeypatch.setattr(api, "platform_registry", lambda: registry)
    first, second = (bundle.dataset for bundle in _context().sources)
    times = np.arange("2020-01-01", "2020-01-05", dtype="datetime64[D]")
    first = first.isel(lat=slice(1, -1), lon=slice(1, -1)).expand_dims(time=times)
    second = second.expand_dims(time=times)
    for ds in (first, second):
        ds.temperature.attrs.update(physical_definition="air_temperature", temporal_semantics="instantaneous")
    inputs = [api.SearchInput(name + ".nc", role, ds.to_netcdf(engine="scipy"))
              for name, role, ds in (("a", "primary", first), ("b", "background", second))]
    request = dict(task="multisource", variable="temperature", unit="degC", semantic_type="continuous",
                   target_lat=first.lat.values.tolist(), target_lon=first.lon.values.tolist(),
                   target_times=times.astype(str).tolist())
    truth = first.temperature.copy(deep=True).assign_attrs(split="search_validation")
    report = api.submit_search(inputs, request, None, tmp_path, mode="AutonomousField",
        validation=api.SearchValidation(truth, "temperature"),
        budget={"objective_limit": 16, "proposal_limit": 80, "wall_seconds": 40})
    rows = [json.loads(line) for line in (tmp_path / "attempts.jsonl").read_text(encoding="utf-8").splitlines()]
    hits = [r for r in rows if r.get("algorithm") == "fusion.primary_weighted_mean"
            and r.get("planner") == "APE" and r.get("status") == "ELIGIBLE_OUTPUT"]
    assert hits and report["executed_candidates"] <= 16
    row = next(r for r in hits if r["requested_parents"] == ["s0", "s1"])
    assert row["bridge_steps"] == ["bridge.reproject_crs"]
    assert row["metrics"]["denominator"] == truth.size
    assert row["trace"][-1]["operation"] == "fusion.primary_weighted_mean"
    share = row["parameters"]["primary_share"]
    expected = (12 * share + 14 * (1 - share)) if row["parameters"]["primary_index"] == 0 else (14 * share + 12 * (1 - share))
    assert row["metrics"]["RMSE"] == pytest.approx(abs(expected - 12))


def test_autonomous_recovery_executes_unit_bridge_on_separate_search_panels(tmp_path, monkeypatch):
    from copy import copy

    from ecodata.algorithms.contracts import Compatibility
    from ecodata.algorithms.registry import AlgorithmRegistry
    from test_autonomous_decision import Fill, run

    registry = AlgorithmRegistry()
    converter = copy(platform_registry().get("units.harmonize"))
    converter.spec = replace(converter.spec, input_contract=dict(converter.spec.input_contract,
                             parameter_domains={"target_unit": ["cm/day", "mm/day"]}))
    registry.register(converter)

    class FillMillimetres(Fill):
        def compatibility(self, context):
            units = context.sources[0].dataset.p.attrs.get("units")
            return Compatibility(units == "mm/day", ("Daily millimetres required",) if units != "mm/day" else ())

    registry.register(FillMillimetres("fill_daily_mm", 5))
    report = run(tmp_path, monkeypatch, registry, wall_seconds=25, objective_limit=14, proposal_limit=30)
    rows = [json.loads(line) for line in (tmp_path / "attempts.jsonl").read_text(encoding="utf-8").splitlines()]
    row = next(r for r in rows if r.get("algorithm") == "fill_daily_mm" and r.get("planner") == "APE"
               and r.get("status") == "ELIGIBLE_OUTPUT")
    assert row["bridge_steps"] == ["units.harmonize"]
    assert row["metrics"]["objective"] == pytest.approx(0)
    assert all([s["operation"] for s in trace][-2:] == ["units.harmonize", "fill_daily_mm"]
               for trace in row["panel_traces"])
    assert report["best_single"]["algorithm_nodes"] == 1
    assert set(report["protocol"]["search_groups"]).isdisjoint(report["protocol"]["confirmation_groups"])
