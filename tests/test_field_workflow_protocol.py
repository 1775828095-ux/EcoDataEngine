"""Exact field identifiers for desktop recipe, advisory and station graph trials."""
import pytest

from ecodata.desktop import recommendations as rec
from ecodata.desktop import service
from ecodata.desktop.release_gate import allowed, selectable


def task(codes=("D2.F1", "D1.F1"), **kwargs):
    scan = {"rows": [
        {"fields": [{"name": "rain", "original_header": "P"}], "metadata": {"source_role": "primary"}},
        {"fields": [{"name": "background"}]}]}
    context = {"fields": list(codes)}
    approved = {"D1.F1": {"variable_name": "rain", "header": "P"},
                "D2.F1": {"variable_name": "background", "header": "background"}}
    protocol = rec.make_field_workflow_protocol(scan, context, {}, approved)
    return dict(id="trial", operation="conversion", context=context, allowed_recipes=[],
                field_workflow_protocol=protocol, **kwargs)


def entry(parent="D1.F1", recipe="field_workflow"):
    return dict(task="trial", recipe=recipe, reason="Use native units", graph=dict(nodes=[
        dict(id="units", algorithm="units.harmonize", parents=[parent], parameters={"target_unit": "mm"})],
        output="units"))


@pytest.mark.parametrize("recipe", ["field_workflow", "generated_graph"])
def test_legacy_uses_exact_field_and_unreleased_trial(recipe):
    candidate = task(advisory_only=True)
    raw = entry(recipe=recipe)
    raw["resource_bindings"] = {"target_grid": "D2.F1"}
    row, = rec.validate({"recommendations": [raw]}, {"tasks": [candidate]})
    assert row["field_workflow"] and row["advisory_only"]
    assert not allowed(row) and not selectable(row)
    assert row["scope"] == {"variable": "rain"}
    assert row["graph"]["nodes"][0]["parents"] == ["source:1"]
    assert raw["graph"]["nodes"][0]["parents"] == ["D1.F1"]
    assert [s["field_id"] for s in row["field_bindings"]] == ["D2.F1", "D1.F1"]
    assert row["resource_bindings"] == {"target_grid": "D2.F1"}


@pytest.mark.parametrize("problem", ["collision", "foreign_field", "variable", "resource", "missing_fields", "duplicate"])
def test_rejects_ambiguous_or_unbound_sources(problem):
    candidate = task(codes=() if problem == "missing_fields" else
                     ("D1.F1", "D1.F1") if problem == "duplicate" else ("D1.F1",))
    raw = entry()
    if problem == "collision":
        raw["graph"]["nodes"][0]["id"] = "D2.F1"
    if problem == "foreign_field":
        raw["graph"]["nodes"][0]["parents"] = ["D3.F1"]
    if problem == "variable":
        raw["variable"] = "Temperature"
    if problem == "resource":
        raw["resource_bindings"] = {"target_grid": "unscanned/"}
    with pytest.raises(ValueError):
        rec.field_workflow_option(raw, candidate)


def test_station_affine_field_workflow_normalizes_named_port_bindings():
    candidate = task()
    raw = entry()
    node = raw["graph"]["nodes"][0]
    node.update(algorithm="fusion.station_grid_affine", parameters={"sampling": "nearest"},
                parents={"observations": "D1.F1", "grid": "D2.F1"})
    option = rec.field_workflow_option(raw, candidate)
    assert option["graph"]["nodes"][0]["parents"] == ["source:0", "source:1"]

    node["parents"] = {"grid": "D2.F1", "reference": "D1.F1"}
    with pytest.raises(ValueError, match=r"units .*missing input ports .*observations.*unexpected input ports .*reference"):
        rec.field_workflow_option(raw, candidate)

    node["parents"] = ["D2.F1"]
    with pytest.raises(ValueError, match=r"requires 2 input.*grid.*observations.*received 1.*source:0"):
        rec.field_workflow_option(raw, candidate)

    node["parents"] = ["source:0", "source:1", "source:2"]
    with pytest.raises(ValueError, match=r"unknown or forward parent 'source:2'"):
        rec.field_workflow_option(raw, candidate)


def test_native_and_field_graphs_keep_their_own_port_order_and_can_coexist():
    candidate = task(graph_protocol=dict(source_count=1, variable="paired_field"))
    normal = entry("source:0", recipe="generated_graph")
    rows = rec.validate({"recommendations": [entry(), normal]}, {"tasks": [candidate]})
    assert [row["scope"]["variable"] for row in rows] == ["rain", "paired_field"]
    assert not rows[1].get("field_workflow")


def test_catalogue_chain_runs_as_trial_only_for_unambiguous_legacy_input():
    candidate = task(codes=("D1.F1",), requires_sample_acceptance=True)
    raw = dict(task="trial", recipe="registry_advice", algorithms=["constraint.series_nonnegative"])
    summary = dict(tasks=[candidate], shared_algorithm_catalogue=rec.shared_algorithm_catalogue())
    row, = rec.validate(dict(recommendations=[raw]), summary)
    assert row["field_workflow"] and row["graph"]["nodes"][0]["parents"] == ["source:0"]
    with pytest.raises(ValueError):
        rec.validate(dict(recommendations=[entry()]), dict(summary, final_verified_recommendation=True))


def test_detects_field_renamed_since_approval_and_reserved_reference():
    scan = {"rows": [{"fields": [{"name": "changed"}]}], "station_reserved_fields": {(0, "changed", None, None)}}
    context = {"fields": ["D1.F1"]}
    protocol = rec.make_field_workflow_protocol(scan, context, {}, {"D1.F1": {"variable_name": "old"}})
    assert protocol["binding_status"] == "unavailable" and "D1.F1" in protocol["binding_issues"][0]
    protocol = rec.make_field_workflow_protocol(scan, context, {}, {"D1.F1": {"variable_name": "changed"}})
    assert protocol["sources"][0]["protected"]


def test_preview_sends_the_same_exact_ids_accepted_by_the_local_executor():
    import json
    candidate = task()
    approved = service.preview(dict(stage="recommendation", tasks=[candidate]))
    messages = json.loads(approved.body)["messages"]
    assert "field_workflow" in messages[0]["content"]
    message = next(m["content"] for m in messages if m["role"] == "user")
    assert "D2.F1" in message and "source:0" in message

@pytest.mark.parametrize("key,value,other", [
    ("variable", "rain", "background"),
    ("resource_bindings", {"target_grid": "D2.F1"}, {"sample_points": "D1.F1"}),
])
def test_field_graph_accepts_unambiguous_embedded_metadata(key, value, other):
    raw = entry()
    raw["graph"][key] = value
    for _ in range(2):
        row = rec.field_workflow_option(raw, task())
        assert key not in row["graph"] and key in raw["graph"]
        assert (row["scope"]["variable"] if key == "variable" else row[key]) == value
        raw[key] = value
    raw[key] = other
    with pytest.raises(ValueError, match="Conflicting " + key):
        rec.field_workflow_option(raw, task())


def test_unknown_field_workflow_graph_keys_named_in_error():
    raw = entry()
    raw["graph"].update(context={}, internal_metadata=[])
    with pytest.raises(ValueError, match="context, internal_metadata"):
        rec.field_workflow_option(raw, task())


def test_development_observations_available_and_reserved_references_stay_protected():
    scan = {"rows": [{"fields": [{"name": "rain", "role": "observations"}],
                      "metadata": {"source_role": role}} for role in ("observations", "holdout", "observations")],
            "station_reserved_fields": {(2, "rain", None, None)}}
    context = {"fields": ["D1.F1", "D2.F1", "D3.F1"]}
    bound = {"table_index": 1, "route": "station_grid"}
    protocol = rec.make_field_workflow_protocol(scan, context, bound, {})
    assert [source["protected"] for source in protocol["sources"]] == [False, True, True]
