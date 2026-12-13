"""Open catalogue suggestions and actual scoped execution are separate checks."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.registered_graph import (
    apply_prepared_recommendation, execute_field_graph, recommendation_session, run_evidence_agent,
)
from ecodata.algorithms.spatial_fusion_task import SpatialGraph
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.recommendations import validate_graph_option


def graph(*steps):
    nodes, parent = [], "source:0"
    for n, (algorithm, parameters) in enumerate(steps):
        key = f"step{n}"
        nodes.append(dict(id=key, algorithm=algorithm, parents=[parent], parameters=parameters))
        parent = key
    return dict(nodes=nodes, output=parent)


def context():
    days = pd.date_range("2024-01-01", periods=3)
    field = xr.Dataset({"p": ("time", [1., 2., 3.], {
        "units": "mm", "physical_variable": "precipitation_amount",
        "data_kind": "continuous", "temporal_semantics": "instantaneous"})}, coords={"time": days})
    return AlgorithmContext((EcoDataBundle(field),), "p", "continuous", model_constraints={"unit": "mm"})


def test_catalogue_proposal_keeps_unavailable_operation_as_pending(tmp_path):
    registry = platform_registry()
    blocked = registry.get("constraint.series_nonnegative")
    blocked.spec = replace(blocked.spec, status="dependency_missing")
    proposal = graph((blocked.spec.id, {}))
    calls = []
    def provider(payload):
        calls.append(payload)
        return {"graph": proposal, "reason": "Conditional until dependency is installed"}
    with recommendation_session(provider):
        request, _ = apply_prepared_recommendation(
            registry, context(), {"task": "temporal"}, tmp_path, components={"other": {}})
    assert calls[0]["recommendation_scope"]["selection"] == "full_registry"
    assert calls[0]["algorithms"][blocked.spec.id]["executable"] is False
    assert request["recommended_graphs"][0]["graph"] == proposal
    with pytest.raises(ValueError, match="Algorithm unavailable for processing"):
        execute_field_graph(proposal, registry, context())


def test_desktop_accepts_registered_graph_beyond_native_alignment_list():
    proposal = graph(("units.harmonize", {"target_unit": "mm"}))
    protocol = {"source_count": 1, "components": {"temporal.semantic": {}}, "variable": "p"}
    assert validate_graph_option({"graph": proposal}, protocol)["graph"] == proposal
    option = validate_graph_option({"graph": proposal}, protocol, for_recommendation=True)
    data, _ = execute_field_graph(option["graph"], platform_registry(), context(), auto_bridge=True)
    np.testing.assert_array_equal(data.p, [1., 2., 3.])


class EmptyEvidence:
    def spec(self):
        return []
    def sample(self):
        return []
    def inventory(self):
        return {}


@pytest.mark.parametrize("full_catalogue_only", [False, True])
def test_development_trial_executes_non_native_steps_and_returns_failure_evidence(tmp_path, full_catalogue_only):
    runtime = SpatialGraph(dict(variable="p", unit="mm", registry_expansion=False, nonnegative=True,
                                temporal_semantics="instantaneous", allow_training=True,
                                physical_variable="precipitation_amount"),
                           dict(objective_limit=40, wall_seconds=30))
    src = runtime.intern("spatial.source", [], {"index": 0})
    components, resources = runtime.recommendation_ports(0)
    steps = graph(("units.harmonize", {"target_unit": "mm"}), ("constraint.series_nonnegative", {}))
    conditional = graph(("bias.prior_series_ratio", {}))
    values = np.array([[-1., 2.], [3., 4.], [6., -5.]])
    cohort = dict(query_count=2, allxy=np.array([[1., 2.], [3., 4.]]), sxy=np.empty((0, 2)),
                  times=pd.date_range("2024-01-01", periods=3), sources=[values])
    seen = []
    def provider(payload):
        seen.append(payload)
        turn = payload["turn"]
        if turn == 1:
            assert "constraint.series_nonnegative" in payload["algorithms"]
            assert "components" not in payload and "discovery" not in payload
            assert {spec.id for spec in runtime.registry.specs()} <= payload["algorithms"].keys()
            assert "spatial.idw" in payload["algorithms"]
            return {"action": "propose", "graph": conditional, "reason": "Try the retained fitted model"}
        if turn == 2:
            assert "fitted coefficients" in payload["previous_feedback"]["reason"]
            return {"action": "propose", "graph": steps, "reason": "Use a field-only chain"}
        return {"action": "stop"}
    def trial(proposal):
        key = runtime.bind_recommendation(proposal["graph"], [src], components, resources)
        verified = runtime.executor(cohort, "development").run(runtime.nodes(key), key)
        np.testing.assert_array_equal(verified["outputs"]["field"].value, np.maximum(values, 0))
        assert [row["operation"] for row in verified["trace"]][-2:] == [
            "units.harmonize", "constraint.series_nonnegative",
        ]
        assert not runtime.field_operations
        return {"status": "PASS", "coverage": 1.0}
    with recommendation_session(provider):
        receipt = run_evidence_agent(runtime.registry, context(), {"task": "spatial"}, tmp_path,
                                     evidence=EmptyEvidence(), trial=trial, baseline=[],
                                     components=components, resources=resources, on_wait=lambda _: None,
                                     public_operations={"spatial.idw": components["spatial.idw"]}
                                     if full_catalogue_only else None)
    assert [row["status"] for row in receipt["development_trials"]] == ["REJECTED", "PASS"]
    assert len(seen) == 3

def test_native_two_parent_shortcut_does_not_limit_registry_arity():
    runtime = SpatialGraph(dict(variable="p", unit="mm", temporal_semantics="instantaneous",
                                physical_variable="precipitation_amount"),
                           dict(objective_limit=40, wall_seconds=30))
    sources = [runtime.intern("spatial.source", [], {"index": i}) for i in range(3)]
    components, resources = runtime.recommendation_ports(0)
    assert components["fusion.primary_weighted_mean"]["source_arity"] == 2
    proposal = dict(nodes=[dict(id="mix", algorithm="fusion.primary_weighted_mean",
                                parents=["source:0", "source:1", "source:2"],
                                parameters={"primary_index": 0, "primary_share": 0.75})], output="mix")
    values = [np.full((3, 2), n, dtype=float) for n in (4, 8, 16)]
    cohort = dict(query_count=2, allxy=np.array([[1., 2.], [3., 4.]]), sxy=np.empty((0, 2)),
                  times=pd.date_range("2024-01-01", periods=3), sources=values)
    key = runtime.bind_recommendation(proposal, sources, components, resources)
    verified = runtime.executor(cohort, "development").run(runtime.nodes(key), key)
    np.testing.assert_allclose(verified["outputs"]["field"].value, 6.0)


def test_legacy_route_can_recommend_outside_fixed_recipes_with_pending_status():
    from ecodata.desktop.recommendations import shared_algorithm_catalogue, validate

    plan = dict(tasks=[dict(id="legacy", operation="fusion", requires_sample_acceptance=True)],
                shared_algorithm_catalogue=shared_algorithm_catalogue())
    rows = validate(dict(recommendations=[dict(task="legacy", recipe="registry_advice",
                         algorithms=["bridge.grid_to_points", "constraint.series_nonnegative"],
                         reason="Try sampling first")]), plan)
    assert rows[0]["catalogue_algorithms"] == ["bridge.grid_to_points", "constraint.series_nonnegative"]
    assert rows[0]["advisory_only"] is True and rows[0]["steps"] == []

def test_package_headers_and_bounded_profile_keep_coverage_unverified(tmp_path):
    from ecodata.algorithms.registered_graph import proposal_request
    from ecodata.desktop.file_cards import describe, netcdf_header

    csv = describe("data.csv", 40, b"time,rain_mm\n2024-01-01,1.5\n2024-01-03,4.5\n")
    assert csv["data_profile"]["fields"] == ["time", "rain_mm"]
    assert "1.5" not in str(csv["data_profile"])
    source = context().sources[0].dataset
    large = source.broadcast_like(xr.Dataset(coords={"point": np.arange(2048)}))
    p = tmp_path / "source.nc"
    large.to_netcdf(p)
    assert netcdf_header(p)["fields"][0]["unit"] == "mm"
    with xr.open_dataset(p) as actual:
        ctx = replace(context(), sources=(EcoDataBundle(actual),))
        payload = proposal_request(platform_registry(), ctx, {"task": "temporal"})
    profile = payload["sources"][0]["data_profile"]
    assert profile["dimensions"] == {"time": 3, "point": 2048}
    assert np.prod(list(profile["sampled_dimensions"].values())) <= 4096
    assert profile["sample_only"]
    assert profile["coordinates"]["time"]["coverage_continuity"] == "unverified"


def test_feedback_replans_real_graph_and_does_not_run_duplicate(tmp_path):
    from ecodata.algorithms.registered_graph import failure_feedback

    registry, ctx = platform_registry(), replace(context(), model_constraints={"unit": "mm", "nonnegative": True})
    first = graph(("units.harmonize", {"target_unit": "K"}))
    fixed = graph(("units.harmonize", {"target_unit": "mm"}), ("constraint.series_nonnegative", {}))
    executed, messages = [], []

    def provider(message):
        messages.append(message)
        if len(messages) == 1:
            assert message["sources"][0]["port_state"]["unit"] == "mm"
            return {"graph": first}
        failure = message["previous_trials"][0]["failure"]
        assert failure["category"] == "input_contract"
        assert failure["algorithm"] == "units.harmonize"
        assert failure["actual_inputs"]["p0"]["field_state"]["unit"] == "mm"
        assert "K" in failure["reason"]
        return {"graph": first if len(messages) == 2 else fixed}

    def trial(proposal):
        executed.append(proposal["graph"])
        try:
            output, _ = execute_field_graph(proposal["graph"], registry, ctx)
        except (ValueError, KeyError) as error:
            return dict(status="REJECTED", failure=failure_feedback(error))
        np.testing.assert_array_equal(output.p, [1., 2., 3.])
        return dict(status="PASS")

    with recommendation_session(provider):
        reply, _ = apply_prepared_recommendation(registry, ctx, {"task": "temporal"}, tmp_path, trial=trial)
    assert executed == [first, fixed]
    assert reply["recommended_graphs"][0]["graph"] == fixed


@pytest.mark.parametrize("stage", [
    "plan", "algorithm", "recommendation", "station_proposal", "bayesian_revision",
    "registered_graph", "wrf_station_gap_recommendation",
])
def test_all_algorithm_proposal_payloads_use_full_catalogue(stage):
    import json
    from ecodata.desktop import service

    native = {"units.harmonize": {}}
    task = dict(id="test", operation="fusion", field_workflow_protocol={
        "sources": [{"id": "source:0", "field_id": "D1.F1", "field_profile": {"unit": "K"},
                     "perturbed_samples": [280.0, 281.0]}]},
        graph_protocol={"components": native, "source_count": 1, "sources": [{"id": "source:0"}],
                        "legacy_recipes": "PRIVATE_SHORTCUT"},
        allowed_recipes=[{"id": "private", "steps": ["units.harmonize"]}],
        executable_components={"time_matching": {"station.time.exact": "exact"}},
        pretrial_evidence={"distinguishing_steps": {"private": ["units.harmonize"]}})
    if stage == "algorithm":
        task["methods"] = ["units.harmonize"]
    profile = {"variable": "air_temperature", "unit": "K"}
    preview = service.preview(dict(stage=stage, tasks=[task], data_profiles={"D1": profile},
                                   allowed_algorithms=[{"id": "units.harmonize"}],
                                   allowed_recipes=task["allowed_recipes"], discovery={"root_eligible": [1]}))
    payload = json.loads(json.loads(preview.body)["messages"][1]["content"])
    algorithms = payload.get("algorithms") or payload["shared_algorithm_catalogue"]
    assert {spec.id for spec in platform_registry().specs()} <= algorithms.keys()
    assert "input_ports" in algorithms["fusion.series_missing_fallback"]
    assert payload["data_profiles"]["D1"] == profile
    source = payload["tasks"][0]["field_workflow_protocol"]["sources"][0]
    assert "perturbed_samples" not in source
    assert source["sample_summary"] == dict(n=2,zeros=0,negative=0)
    assert payload["tasks"][0]["time_matching_rules"] == {"station.time.exact": "exact"}
    encoded = json.dumps(payload)
    assert not any('"' + key + '"' in encoded for key in (
        "allowed_algorithms", "allowed_recipes", "legacy_recipes", "components",
        "executable_components", "distinguishing_steps", "methods"))
    assert json.loads(preview.summary)["tasks"][0]["graph_protocol"]["components"] == native


def test_final_selection_only_exposes_measured_results():
    import json
    from ecodata.desktop import service

    task = dict(id="confirmation", allowed_recipes=[dict(id="R1", description="已完成独立复核")])
    preview = service.preview(dict(stage="recommendation", final_verified_recommendation=True, tasks=[task]))
    payload = json.loads(json.loads(preview.body)["messages"][1]["content"])
    assert payload["tasks"][0]["verified_results"] == task["allowed_recipes"]
    assert "allowed_recipes" not in payload["tasks"][0]
    assert json.loads(preview.summary)["tasks"][0]["allowed_recipes"] == task["allowed_recipes"]
