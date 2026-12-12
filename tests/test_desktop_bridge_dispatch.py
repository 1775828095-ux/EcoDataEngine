import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.port_contracts import PortState
from ecodata.desktop import recommendations
from test_cross_library_composition import _grid_bundle
from test_desktop_simple_flow import window


@pytest.mark.parametrize(("dims", "kind"), [
    (("time",), "time_series"), (("station", "time"), "point_table"),
    (("time", "lat", "lon"), "timed_grid"), (("y", "x"), "rectilinear_grid"),
    (("feature",), "grid"),
])
def test_preview_describes_same_geometry_as_runtime(dims, kind):
    ds = xr.Dataset({"v": (dims, np.ones((2,) * len(dims)))})
    state = recommendations.alignment_source_state({
        "dimensions": dims, "coordinate_reference": {"status": "companion_missing"},
    })
    assert state["kind"] == PortState.from_dataset(ds, "v").kind == kind
    assert state["crs"] is None


def test_selected_alignment_replans_against_bound_data(window, monkeypatch):
    from ecodata.desktop import __main__ as desktop, selected_processing

    declared_crs = {"status": "declared", "authority": "EPSG:4326"}
    states = [
        recommendations.alignment_source_state(dict(dimensions=["lat", "lon"], unit=unit,
                                                     coordinate_reference=declared_crs))
        for unit in ["K", "degC"]
    ]
    registry = platform_registry()
    option = recommendations.validate_graph_option(
        dict(graph=dict(nodes=[dict(id="blend", algorithm="fusion.primary_weighted_mean",
                                   parents=["source:0", "source:1"],
                                   parameters=dict(primary_index=0, primary_share=0.75))], output="blend")),
        dict(source_count=2, variable="temperature", source_states=states,
             components=recommendations.alignment_graph_components(registry)),
        for_recommendation=True,
    )
    assert option["preview_planner"] == "APE"
    assert "units.harmonize" in option["steps"]
    row = dict(option, task="C1:align_space", execution_release=dict(status="released"))
    window.recommendation_rows = window.selected_recommendations = [row]
    window.scan = {}
    window.gated = {("C1", "align_space"): dict(route="pair_processing", quantity="temperature")}
    selected = []
    monkeypatch.setattr(desktop, "assert_current", lambda scan: None)
    monkeypatch.setattr(selected_processing, "run", lambda scan, tasks, *args, **kwargs: selected.extend(tasks))
    monkeypatch.setattr(window, "work", lambda run, finish, **kwargs: run(lambda message: None))
    window.execute_selected()

    graph = selected[0][1]["recommended_graphs"][0]["graph"]
    assert graph == option["requested_graph"]
    # The two actual sources have already been harmonized by the import step.
    sources = tuple(_grid_bundle(np.full((3, 3), t), source_id=str(t)) for t in (280, 284))
    result = UnifiedAlgorithmPipeline(registry).run_graph(
        AlgorithmContext(sources, "temperature", "continuous", model_constraints={"unit": "K"}),
        graph, auto_bridge=True)
    assert [n["algorithm"] for n in result.report["graph"]["nodes"]] == ["fusion.primary_weighted_mean"]
    np.testing.assert_allclose(result.data.dataset.temperature, 281.0)


def test_reduced_grid_trial_passes_bound_dates_and_keeps_execution_evidence():
    from ecodata.desktop.grid_preparation import remap, trial_recipe
    from ecodata.evaluation.fusion_protocol import fixed_recipe_cohort
    from test_recommendation_chain_repair import grid_pair

    native = grid_pair()
    for ds in native:
        ds["time_bounds"] = (("time", "bound"), np.column_stack((ds.time, ds.time + np.timedelta64(1, "D"))))
    _, cohort = fixed_recipe_cohort(native, native[1], "precipitation")
    inputs = cohort["prediction_inputs"]
    np.testing.assert_array_equal(inputs["times"], cohort["times"])
    assert inputs["conditioning_role"] == "degraded_product"
    assert inputs["source_ids"] == ["fine", "coarse"]
    assert inputs["source_attrs"][1]["temporal_semantics"] == "accumulation"
    assert inputs["source_bounds"][1].equals(native[1].time_bounds)
    np.testing.assert_array_equal(inputs["target_lat"], np.unique(cohort["query"][:, 1]))
    np.testing.assert_array_equal(inputs["target_lon"], np.unique(cohort["query"][:, 0]))
    assert "reference" not in inputs

    aligned = [remap(ds, native[1], "precipitation", "conservative") for ds in native]
    graph = dict(nodes=[dict(id="blend", algorithm="fusion.primary_weighted_mean",
                             parents=["source:0", "source:1"], parameters=dict(primary_index=0, primary_share=0.75))],
                 output="blend")
    _, audit, metrics, _ = trial_recipe(aligned, 1, [], native=native, graph=graph)
    assert metrics and metrics["count"] > 0
    blend = next(row for row in audit["graph_trace"] if row["operation"] == "fusion.primary_weighted_mean")
    assert blend["connection"]["route"] == "direct"
    assert blend["resolved_field_graph"]["nodes"][-1]["algorithm"] == "fusion.primary_weighted_mean"

    # One upstream algorithm now returns metres while the other parent remains in mm.
    # The downstream weighted mean and the assessment retain their original unit contract.
    graph["nodes"].insert(0, dict(id="metres", algorithm="units.harmonize",
                                 parents=["source:1"], parameters={"target_unit": "m"}))
    graph["nodes"][1]["parents"][1] = "metres"
    _, adapted, adapted_metrics, _ = trial_recipe(aligned, 1, [], native=native, graph=graph)
    blend = next(row for row in adapted["graph_trace"] if row["operation"] == "fusion.primary_weighted_mean")
    assert blend["connection"]["route"] == "adapted"
    assert blend["connection"]["planner"] == "APE"
    assert any(step["algorithm"] == "units.harmonize" for path in blend["selected_path"] for step in path["steps"])
    assert adapted_metrics["candidate"]["RMSE"] == pytest.approx(metrics["candidate"]["RMSE"])
