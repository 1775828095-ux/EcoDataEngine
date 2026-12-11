from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from ecodata.algorithms.bridges import UnitHarmonizeBridge
from ecodata.algorithms.field_mutation import GraphMutation
from ecodata.algorithms.registry import AlgorithmRegistry
from ecodata.algorithms.series_fusion import SeriesMissingFallback
from ecodata.core.schemas import EcoDataBundle
from test_field_mutation import engine, model
from test_series_fusion import context, data


def test_real_failed_bridge_uses_next_ape_route_and_records_actual_transition(tmp_path, monkeypatch):
    from ecodata.algorithms import ape_capabilities
    from ecodata.algorithms.ape_planner import plan_operations

    search = engine(tmp_path)
    registry = search.registry
    bridge = UnitHarmonizeBridge()
    alternate = UnitHarmonizeBridge()
    alternate.spec = replace(alternate.spec, id="test.alternate_units")
    registry.register(bridge)
    registry.register(alternate)
    # Offer two registered implementations of the same unit conversion to the
    # real APE solver. Fault only the first route selected by the solver.
    original = ape_capabilities.plan_connection
    def alternatives(registry, local, algorithm, params, *, rejected, resource_only=False):
        paths = original(registry, local, algorithm, params, rejected=rejected, resource_only=resource_only)
        if paths and any(step["algorithm"] == "units.harmonize" for step in paths[0].get(1, [])):
            atom, = paths[0][1]
            return plan_operations({1: [atom]}, {"units.harmonize": [{1: [dict(atom, algorithm=alternate.spec.id)]}]})
        return paths
    monkeypatch.setattr(ape_capabilities, "plan_connection", alternatives)
    support = search.states["s1"].precipitation
    support.values[:] = .2
    support.attrs["units"] = "cm/day"
    try:
        params = {"primary_index": 0}
        spec = registry.get("fusion.series_missing_fallback").spec
        search.reference = search.states["s0"].precipitation.isel(time=[0]).copy(deep=True)
        search.execute("s0", "source_baseline")
        proposal = search.candidate(None, None, spec, search.roots, params, "insert_node")
        first = proposal["adaptation"]["steps"][0]
        def unavailable(local):
            raise ValueError("Test backend unavailable while converting actual support")
        monkeypatch.setattr(registry.get(first), "run", unavailable)
        monkeypatch.setattr(search, "neighbourhood", lambda *args: iter([proposal]))
        bad = proposal["child"]
        frozen = deepcopy(search.records[bad])
        child = search.propose("s0", "structure", "random", search.rng)
        assert child != bad and search.evaluated[child]["status"] == "ELIGIBLE_OUTPUT"
        assert search.evaluated[bad]["status"] == "EXECUTION_FAILED" and search.records[bad] == frozen
        assert search.transitions[-1]["proposed_child"] == bad and search.transitions[-1]["child"] == child
        assert search.edits[child]["adaptation"]["steps"] == [next(x.spec.id for x in (bridge, alternate) if x.spec.id != first)]
        np.testing.assert_allclose(search.states[child].precipitation.values.ravel(), [1, 2, 3, 5, 2])
    finally:
        search.close()


@pytest.mark.parametrize("previously_failed", [False, True])
def test_failed_second_fold_replans_downstream_of_an_unmodified_prefix(tmp_path, previously_failed):
    from ecodata.algorithms.series_fusion import SeriesNonnegative

    registry = AlgorithmRegistry()
    for op in (SeriesNonnegative(), SeriesMissingFallback(), UnitHarmonizeBridge()):
        registry.register(op)
    primary = data([-1, np.nan, 3, 5, 2])
    support = data([2., 2., 2., 2., 2.], source="support")
    ctx = context(primary, support)
    different = support.copy(deep=True)
    different.precipitation.values[:] = .7
    different.precipitation.attrs["units"] = "cm/day"
    second = replace(ctx, sources=(EcoDataBundle(primary), EcoDataBundle(different)))
    reference = primary.precipitation.isel(time=[1]).copy(deep=True)
    reference.values[:] = 2
    folds = [dict(id=name, context=local, registry=registry, reference=reference)
             for name, local in (("first", ctx), ("second", second))]
    search = GraphMutation(ctx, registry, {"soft_guidance": False}, model(), reference, tmp_path,
                           {"objective_limit": 40, "proposal_limit": 80, "wall_seconds": 30}, 7, folds=folds)
    try:
        params = {"primary_index": 0}
        fallback = registry.get("fusion.series_missing_fallback")
        assert fallback.compatibility(replace(ctx, parameters=params)).eligible
        # The candidate edits the prefix. Only the unchanged downstream consumer
        # fails, after the first fold already passed on equal units.
        original = search.intern(fallback.spec.id, search.roots, params)
        edit = search.candidate(original, "s0", registry.get("constraint.series_nonnegative").spec,
                                ["s0"], {}, "insert_node")
        key = edit["child"]
        if previously_failed:
            assert search.execute(key, "fixed_control")["status"] == "EXECUTION_FAILED"
            edit = search.candidate(original, "s0", registry.get("constraint.series_nonnegative").spec,
                                    ["s0"], {}, "insert_node")
        result = search.execute(edit["child"], "three_portrait_initialization")
        assert result["status"] == "ELIGIBLE_OUTPUT" and result["key"] != key
        assert search.evaluated[key]["failed_fold"] == 1
        assert search.edits[result["key"]]["adaptation"]["failed_fold"] == 1
        assert search.records[key]["parents"][0] == search.records[result["key"]]["parents"][0]
        np.testing.assert_allclose(search.fold_outputs[0, result["key"]].precipitation.values.ravel(), [0, 2, 3, 5, 2])
        np.testing.assert_allclose(search.fold_outputs[1, result["key"]].precipitation.values.ravel(), [0, 7, 3, 5, 2])
        assert search.execute(key, "fixed_control")["status"] == "EXECUTION_FAILED"
    finally:
        search.close()
