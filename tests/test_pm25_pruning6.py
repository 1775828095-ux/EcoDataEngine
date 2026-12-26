"""Regression checks for PM2.5 paired-station rollback, without changing gain or risk tests."""
import numpy as np
import pandas as pd

from ecodata.algorithms import dynamic_regime_selection as dr
from ecodata.algorithms import group_optimization as go


def split(n=40, sparse=2):
    blocks = np.arange(n)
    x = pd.DataFrame(dict(pollutant_level=(blocks >= sparse).astype(float)))
    tree = dr.RegimeNode(node_id="parent", candidate_id="raw",
        condition=dr.RegimeCondition(feature="pollutant_level", op="<", threshold=.5),
        left=dr.RegimeNode(node_id="left", candidate_id="base"),
        right=dr.RegimeNode(node_id="right", candidate_id="pass"))
    values = dict(base=np.where(blocks < sparse, 3., 5.), raw=np.full(n, 9.), **{"pass":np.full(n, 4.)})
    return tree, x, values, blocks


def prune(data):
    tree, x, vals, days = data
    result, log = dr.prune_honest_tree(tree, x, vals, np.zeros(len(x)), days, days >= 0,
        budget=dr.resolve_scale_budget(len(days), days), rollback_base="base",
        protect_station_groups=True)
    return result, log


def test_equal_children_must_not_restore_the_parent():
    data = split(sparse=20)
    data[0].right.candidate_id = "base"
    tree, log = prune(data)
    assert log[-1]["reason"] == "same_winner_no_split_need"
    assert tree.condition is None and tree.candidate_id == "base"
    assert tree.reason == "local_baseline_fallback"


def test_sparse_background_can_keep_supported_sibling_only():
    data = split()
    tree, log = prune(data)
    assert log[0]["reason"] == "sparse_branch_kept_at_baseline"
    assert tree.left.candidate_id == "base" and tree.right.candidate_id == "pass"
    data[0].left.candidate_id = "raw"
    assert prune(data)[1][0]["reason"] == "insufficient_independent_units"
    data[0].left.candidate_id = "base"
    data[2]["pass"][:] = 5.
    assert prune(data)[1][-1]["reason"] == "unrepeatable_honest_gain"


def test_excessive_jump_still_blocks_a_sparse_split():
    data = split()
    data[2]["base"][:] = 5.
    assert prune(data)[1][-1]["reason"] == "excessive_boundary_jump"


def test_empty_group_and_incomplete_prediction_are_not_supported():
    assert prune(split(sparse=0))[1][0]["reason"] == "insufficient_independent_units"
    data = split()
    data[2]["pass"][-1] = np.nan
    assert prune(data)[1][-1]["reason"] == "incomplete_validation_coverage"


def test_equal_background_cannot_be_overridden_by_better_pooled_parent():
    data = split(sparse=20)
    raw, x, vals, days = data
    raw.right.candidate_id = "base"
    vals["raw"][:] = 1.
    tree, _ = prune(data)
    reviewed, info = dr._guard_frozen_groups(tree, x, vals, np.zeros(len(x)), days,
        days<20, days>=20, days<0, "base","raw", .2,
        dr.resolve_scale_budget(len(days), days), {}, protect_station_groups=True)
    assert reviewed.candidate_id == "base" and "verified_root" not in info


def test_unchanged_sparse_days_cannot_supply_missing_wins():
    data = split()
    data[2]["pass"][:20] = 1.
    data[2]["pass"][20:] = 5.01
    result, log = prune(data)
    assert result.candidate_id == "base"
    assert log[-1]["reason"] == "unrepeatable_across_blocks"
    assert log[-1]["details"]["block_wins"] == 18
    assert log[-1]["details"]["evaluated_blocks"] == 38


def test_nested_merge_cannot_revive_a_vetoed_parent():
    tree, x, vals, days = split(n=60, sparse=30)
    x["pollutant_level"] = days
    tree.condition.threshold = 30.
    tree.left = dr.RegimeNode(node_id="inner",candidate_id="raw",
        condition=dr.RegimeCondition(feature="pollutant_level",op="<",threshold=15),
        left=dr.RegimeNode(node_id="a",candidate_id="pass",reason="verified_safe_substitute"),
        right=dr.RegimeNode(node_id="b",candidate_id="pass",reason="verified_safe_substitute"))
    tree.right.candidate_id = "base"
    vals["raw"][:] = 0.
    vals["pass"][:] = 2.
    result, log = prune((tree,x,vals,days))
    assert log[0]["reason"] == "same_winner_no_split_need"
    assert result.candidate_id == "base"
    assert result.left.candidate_id == "pass"


def test_sparse_enhancement_is_withdrawn_before_pruning():
    tree, x, vals, days = split(n=80,sparse=2)
    vals["raw"][:] = 1.
    result, audit = go.optimize(tree,x,vals,np.zeros(80),days,days<40,days>=40,
        "base", dr.resolve_scale_budget(len(days),days),.01,.5,
        peak_limit=.2,protect_station_groups=True)
    assert result.left.candidate_id == "base"
    assert audit["groups"][0]["rollback"] == "insufficient_group_support"


def test_paired_release_evidence_matches_locked_roster():
    from tools.downstream.pm25_verify6 import FOLDER, compare
    observed = compare()
    pd.testing.assert_frame_equal(observed, pd.read_csv(FOLDER/"summary.csv"))
    revised = observed.query("version=='after'")
    assert revised.returned_parent.sum() == 0
    assert revised.sites.sum() == 104 and revised.days.sum() == 6240


def test_pm25_aliases_provide_same_station_feature_and_guard():
    from ecodata.algorithms.environment_features import levels, is_pm25
    for name in ("PM2.5","PM₂.₅","pm2p5","PM25","PM_2_5"):
        assert is_pm25(name)
        assert "pollutant_level" in levels(np.ones(2),name,"ug/m3")
    for name in ("PM10","PM250","O3","PM","rain"):
        assert not is_pm25(name)
