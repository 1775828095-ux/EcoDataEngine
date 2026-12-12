import numpy as np
import pytest

from ecodata.algorithms.bridges import UnitHarmonizeBridge
from ecodata.algorithms.dag import DAGError
from ecodata.algorithms.registered_graph import execute_recommendation
from test_field_mutation import engine


@pytest.mark.parametrize("source_only", [False, True])
def test_ape_delivers_requested_output_unit_after_actual_result(tmp_path, source_only):
    search = engine(tmp_path)
    try:
        search.registry.register(UnitHarmonizeBridge())
        for ds in search.states.values():
            ds.precipitation.attrs["units"] = "cm/day"
            ds.precipitation.values[:] /= 10
        graph = dict(nodes=[], output="source:1") if source_only else dict(nodes=[
            dict(id="fill", algorithm="fusion.series_missing_fallback", parents=["source:0", "source:1"],
                 parameters={"primary_index": 0})], output="fill")
        recommendation = dict(graph=graph)
        key = execute_recommendation(search, recommendation)
        values = search.states[key].precipitation
        assert values.attrs["units"] == "mm/day"
        np.testing.assert_allclose(values.values.ravel(), [2]*5 if source_only else [1, 2, 3, 5, 2])
        assert search.evaluated[key]["status"] == "ELIGIBLE_OUTPUT"
        assert search.records[key]["operation"] == "units.harmonize"
        parent, = search.records[key]["parents"]
        assert search.states[parent].precipitation.attrs["units"] == "cm/day"
        assert search.records[parent]["operation"] == ("source" if source_only else "fusion.series_missing_fallback")
        receipt, = [step for step in recommendation["adaptation"] if step.get("edge") == "task_output"]
        assert (receipt["planner"], receipt["status"], receipt["output_key"]) == ("APE", "EXECUTED", key)
    finally:
        search.close()


@pytest.mark.parametrize("unit", ["K", "unknown"])
def test_terminal_unit_needs_compatible_declared_dimensions(tmp_path, unit):
    search = engine(tmp_path)
    try:
        search.registry.register(UnitHarmonizeBridge())
        search.states["s1"].precipitation.attrs["units"] = unit
        proposal = dict(graph=dict(nodes=[], output="source:1"))
        with pytest.raises(DAGError):
            execute_recommendation(search, proposal)
        assert not proposal.get("adaptation")
    finally:
        search.close()


def test_unit_conversion_cannot_release_failed_numerical_evaluation(tmp_path):
    search = engine(tmp_path)
    try:
        search.registry.register(UnitHarmonizeBridge())
        search.states["s1"].precipitation.attrs["units"] = "cm/day"
        def fail_score(_):
            raise ValueError("No targets on the locked reference")
        search.evaluator = fail_score
        proposal = dict(graph=dict(nodes=[], output="source:1"))
        with pytest.raises(DAGError):
            execute_recommendation(search, proposal)
        receipt, = proposal["adaptation"]
        assert receipt["status"] == "REJECTED"
        assert "locked reference" in receipt["reason"]
    finally:
        search.close()


def test_common_graph_stops_on_shared_call_limit_before_replanning(monkeypatch):
    from ecodata.algorithms import ape_capabilities
    from ecodata.algorithms.registered_graph import execute_field_graph
    from ecodata.algorithms.registry import AlgorithmRegistry
    from ecodata.algorithms.search_accounting import SearchAccount
    from ecodata.algorithms.series_fusion import SeriesNonnegative
    from test_series_fusion import context, data

    registry = AlgorithmRegistry()
    registry.register(SeriesNonnegative())
    registry.register(UnitHarmonizeBridge())
    graph = dict(nodes=[
        dict(id="nonnegative", algorithm="constraint.series_nonnegative", parents=["source:0"]),
        dict(id="units", algorithm="units.harmonize", parents=["nonnegative"], parameters={"target_unit": "cm/day"}),
    ], output="units")
    account = SearchAccount(1, 60)
    monkeypatch.setattr(ape_capabilities, "plan_connection", lambda *a, **kw: pytest.fail("replanned past budget"))
    with pytest.raises(DAGError) as failure:
        execute_field_graph(graph, registry, context(data([-1, 2, 3])), auto_bridge=True,
                            account=account, phase="sample_review")
    assert failure.value.details["budget_exhausted"] is True
    assert not failure.value.details.get("connection_attempts")
    assert [(event["algorithm"], event["phase"], event["status"]) for event in account.events] == [
        ("constraint.series_nonnegative", "sample_review", "PASS"),
    ]


def test_station_partition_delivers_actual_accumulations_on_requested_keys():
    from copy import deepcopy
    import pandas as pd
    from ecodata.algorithms.paired_station_search import predict_partition

    dates = pd.date_range("2007-01-01 12:00", periods=14)
    frame = pd.DataFrame(dict(station="A", latitude=43., longitude=-94., grid_time=dates,
                              interval_start=dates-pd.Timedelta(days=1), interval_end=dates,
                              background=np.arange(14.)+1))
    training = frame.iloc[:10].assign(observed=np.arange(10.)+1)
    query = frame.iloc[10:].iloc[::-1]
    graph = dict(nodes=[dict(id="cm", algorithm="units.harmonize", parents=["source:0"],
                             parameters={"target_unit": "cm"})], output="cm")
    original = deepcopy(graph)
    prediction = predict_partition(graph, training, query, "precipitation", "mm",
                                   temporal_semantics="accumulation", measure_coverage=True)
    assert graph == prediction.attrs["requested_graph"] == original
    assert prediction.index.equals(pd.MultiIndex.from_frame(query[["station", "grid_time"]]))
    np.testing.assert_allclose(prediction, query.background)
    route, = prediction.attrs["execution_routes"]
    assert route["route"] == "adapted" and route["planner"] == "APE"
    last = route["graph"]["nodes"][-1]
    assert last["parents"] == ["cm"] and last["parameters"] == {"target_unit": "mm"}
    assert prediction.attrs["step_output_coverage"][-1]["nonfinite"] == 0
    with pytest.raises(ValueError, match="application:.*interval_start and interval_end"):
        predict_partition(graph, training, query.drop(columns="interval_start"), "precipitation", "mm",
                          temporal_semantics="accumulation")
    with pytest.raises(ValueError, match="training:.*positive"):
        predict_partition(graph, training.assign(interval_end=training.interval_start), query, "precipitation", "mm",
                          temporal_semantics="accumulation")
