import numpy as np
import pandas as pd
import pytest

from ecodata.algorithms import dynamic_regime_selection as dr
from ecodata.algorithms.group_optimization import optimize, materialize
from ecodata.desktop.paired_risk import PEAK_LIMIT
from ecodata.desktop.recommendations import recommend_regime_plan


def partition():
    return dr.RegimeNode(node_id="all", candidate_id="global",
        condition=dict(feature="area", op="<", threshold=1),
        left=dict(node_id="risk", candidate_id="global"),
        right=dict(node_id="stable", candidate_id="global"))


def test_frozen_local_rollback_keeps_other_region_and_does_not_relearn():
    days = np.repeat(np.arange(80), 24)
    area = np.tile(np.repeat([0, 1], [14, 10]), 80)
    x = pd.DataFrame(dict(area=area))
    sealed = days >= 60
    discovery = dr.split_honest_blocks(days, confirmation_mask=sealed, seed=42)["discovery"]
    preds = dict(base=np.zeros(len(days)), **{"global":np.ones(len(days))})
    target = np.where(discovery | (area == 1), 1., 0.)

    def run(y):
        return recommend_regime_plan(x, preds, y, days, confirmation_mask=sealed, seed=42,
            task_id="paired_fusion", review_unit="mm", baseline_id="base", refine_groups=True,
            initial_classification=partition().model_dump(), fixed_strata=np.zeros(len(days)))

    result = run(target)
    assert result["verdict"] == "DYNAMIC_VALIDATED"
    assert result["group_optimization"]["groups"][0]["reason"] == "local_baseline_fallback"
    assert result["batch_review"]["status"] == "checked"
    values, keys = dr.apply_frozen_policy(result["frozen_tree"], x, preds)
    np.testing.assert_array_equal(values, area)
    assert set(keys) == {"base","global"}
    changed = run(np.where(sealed, 1.-target, target))
    assert result["frozen_tree"] == changed["frozen_tree"]
    assert result["group_optimization"] == changed["group_optimization"]
    assert changed["verdict"] != "DYNAMIC_VALIDATED"


@pytest.mark.parametrize("peak, ordinary, replace", [(3., .61, True), (2., 0., False), (3., 0., False)])
def test_repair_needs_independent_gain_and_keeps_safe_group(peak, ordinary, replace):
    days = np.repeat(np.arange(40), 20)
    area = np.tile([0, 1], 400)
    x = pd.DataFrame(dict(area=area))
    # Lowest average error on the first group, but unsafe every twentieth day.
    spike = np.where(days%20 == 0, np.where(days<20,2.,peak), np.where(days<20,0.,ordinary))
    p = {"base":np.ones(len(days)), "global":np.where(area == 0, .95, 0.),
         "spike":np.where(area == 0, spike, 3.), "safe":np.where(area == 0, .6, 3.)}
    chosen, details = optimize(partition(), x, p, np.zeros(len(days)), days, days<20, days>=20,
        "base", dr.resolve_scale_budget(len(days), days), .01, .5, peak_limit=PEAK_LIMIT)
    assert details["local_repair"] is replace
    assert chosen.right.candidate_id == "global" and "replaces" not in details["groups"][1]
    if not replace:
        check = details["repair_comparison"]
        assert check["block_win_fraction"] < .5
        if peak == 3.:
            assert check["validation_rmse"] < check["comparator_rmse"]
        assert chosen.left.candidate_id == "spike"
        return
    assert details["groups"][0]["alternative"] == "safe"
    materialize(p, details["recipes"], details["recipes"])
    values, _ = dr.apply_frozen_policy(chosen, x, p)
    assert values.max() <= 1+PEAK_LIMIT
    assert np.sqrt(np.mean(values**2)) < np.sqrt(np.mean(p["global"]**2))


def test_collapse_must_not_reinstate_rejected_parent():
    tree = partition()
    tree.left = tree.left.model_copy(update=dict(candidate_id="base",reason="local_baseline_fallback"))
    days = np.arange(12)
    x = pd.DataFrame(dict(area=(days>0).astype(int)))
    p = {"base":np.zeros(12), "global":np.ones(12)}
    pruned, log = dr.prune_honest_tree(tree, x, p, np.ones(12), days, days>=0,
        budget=dr.resolve_scale_budget(12,days), rollback_base="base")
    assert log[0]["reason"] == "insufficient_independent_units"
    assert pruned.condition is None and pruned.candidate_id == "base"


def test_merge_of_identical_verified_replacements_cannot_restore_rejected_parent():
    # A non-rain repair may assign the same safe predictor to two leaves.
    tree = partition()
    for leaf in (tree.left, tree.right):
        leaf.candidate_id = "alternative"
        leaf.reason = "verified_safe_substitute"
    days = np.arange(60)
    x = pd.DataFrame(dict(area=days % 2))
    preds = {"base": np.ones(60), "global": np.full(60, 5.), "alternative": np.zeros(60)}
    pruned, _ = dr.prune_honest_tree(tree, x, preds, np.zeros(60), days, days >= 0,
                                    budget=dr.resolve_scale_budget(60, days), rollback_base="base")
    assert pruned.condition is None
    assert pruned.candidate_id == "alternative"
    assert pruned.reason == "verified_safe_substitute"


def test_failed_nested_replacement_never_reinstates_a_risky_ancestor():
    tree = partition()
    tree.left = partition().model_copy(update={"node_id": "inner"})
    tree.left.condition.feature = "local"
    tree.left.left.candidate_id = "alternative"
    tree.left.left.reason = "verified_safe_substitute"
    days = np.arange(60)
    # One unconfirmed inner leaf, then a sparse sibling of the parent split.
    x = pd.DataFrame(dict(area=(days == 59).astype(int), local=(days != 0).astype(int)))
    preds = {"base": np.ones(60), "global": np.full(60, 5.), "alternative": np.zeros(60)}
    pruned, log = dr.prune_honest_tree(tree, x, preds, np.zeros(60), days, days >= 0,
                                     budget=dr.resolve_scale_budget(60, days), rollback_base="base")
    assert [entry["node_id"] for entry in log] == ["inner", "all"]
    assert pruned.candidate_id == "base" and pruned.reason == "local_baseline_fallback"
