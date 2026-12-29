"""Promotion after a merge may never export local harm to another region."""
import numpy as np
import pandas as pd
import pytest

from ecodata.algorithms import dynamic_regime_selection as dr


def example():
    days = np.repeat(np.arange(20), 20)
    pos = np.tile(np.arange(20), 20)
    x = pd.DataFrame({"pollutant_level": pos + (days % 10 - 5) * .1})
    tree = dr.RegimeNode(node_id="root", candidate_id="base",
        condition=dict(feature="pollutant_level", op="<", threshold=9.5),
        left=dict(node_id="L", candidate_id="a", reason="verified_safe_substitute"),
        right=dict(node_id="R", candidate_id="b", reason="verified_safe_substitute"))
    values = dict(base=np.full(len(days), 10.),
                  a=np.where(pos < 10, 1., 4.),
                  b=np.full(len(days), 8.))
    return tree, x, values, days


def prune(data, *, training=None, probes=None, truth=None, partition=None):
    tree, x, values, days = data
    return dr.prune_honest_tree(
        tree, x, values, np.zeros(len(days)) if truth is None else truth,
        days, days >= 10, budget=dr.resolve_scale_budget(len(days), days),
        rollback_base="base", protect_station_groups=True,
        discovery_mask=days < 10 if training is None else training,
        discovery_probes=probes, original_partition=partition)


def test_extension_must_be_safe_in_every_original_region():
    data = example()
    _, x, values, _ = data
    values["a"][x.pollutant_level >= 9.5] = 13.
    assert np.mean(values["a"] ** 2) < np.mean(values["base"] ** 2)
    # The other candidate would beat this one globally; make sure it cannot
    # be used as a second attempt after validation has vetoed the first.
    values["b"][:] = 9.5
    result, log = prune(data)
    assert result.candidate_id == "base" and result.reason == "local_baseline_fallback"
    assert log[-1]["reason"] == "excessive_boundary_jump"
    assert log[-1]["details"]["substitute_review"]["region"] == "R"


def test_only_development_can_choose_the_candidate_and_validation_cannot_retry():
    data = example()
    _, _, values, days = data
    values["b"][days >= 10] = 2.
    result, log = prune(data)
    assert result.candidate_id == "a" and result.reason == "verified_safe_substitute"
    # Only a tiny gain over validation background. Never promote the runner-up.
    values["a"][days >= 10] = 9.99
    result, log = prune(data)
    assert result.candidate_id == "base"
    audit = log[-1]["details"]["substitute_review"]
    assert audit == {"candidate": "a", "phase": "validation", "veto": "insufficient_gain"}


def test_rollback_cannot_be_overridden_by_a_safe_sibling():
    data = example()
    tree, _, _, _ = data
    tree.right.candidate_id = "base"
    tree.right.reason = "local_baseline_fallback"
    result, _ = prune(data)
    assert result.candidate_id == "base" and result.reason == "local_baseline_fallback"


def test_risk_probes_cannot_supply_support_or_hide_local_harm():
    data = example()
    _, _, values, days = data
    few, _ = prune(data, training=days < 1, probes=(days >= 1) & (days < 10))
    assert few.candidate_id == "base"
    values["a"][days == 9] = 20.
    result, log = prune(data, training=days < 9, probes=days == 9)
    assert result.candidate_id == "base"
    assert log[-1]["details"]["substitute_review"]["veto"] == "probe_risk"
    with pytest.raises(ValueError, match="disjoint"):
        prune(data, training=days <= 10)


def test_diluted_station_branch_needs_original_gain_on_active_rows():
    days = np.arange(60)
    frame = pd.DataFrame({"signal": (days < 10).astype(float)})
    tree = dr.RegimeNode(node_id="root", candidate_id="base",
        condition=dict(feature="signal", op="<", threshold=.5),
        left=dict(node_id="unchanged", candidate_id="base", reason="local_baseline_fallback"),
        right=dict(node_id="active", candidate_id="alt", reason="local_gain_verified"))
    base = np.where(days < 10, 1., 10.)
    values = {"base": base, "alt": base.copy()}
    for alternative, keep in ((.98, True), (.995, False), (1., False)):
        values["alt"][days < 10] = alternative
        assert np.linalg.norm(values["alt"]) > .99 * np.linalg.norm(base)
        result, _ = dr.prune_honest_tree(
            tree, frame, values, np.zeros(60), days, days >= 0,
            budget=dr.resolve_scale_budget(60, days), rollback_base="base",
            protect_station_groups=True)
        assert (result.condition is not None) is keep



def test_small_split_cannot_displace_a_useful_uniform_correction():
    days = np.arange(60)
    frame = pd.DataFrame({"signal": (days < 10).astype(float)})
    tree = dr.RegimeNode(node_id="root", candidate_id="uniform",
        condition=dict(feature="signal", op="<", threshold=.5),
        left=dict(node_id="unchanged", candidate_id="uniform", reason="no_local_gain"),
        right=dict(node_id="active", candidate_id="local", reason="local_gain_verified"))
    parent = np.where(days < 10, 1., 10.)
    values = {"base": parent + 3., "uniform": parent, "local": parent.copy()}
    # Two percent in the small region, but far below one percent overall.
    values["local"][days < 10] = .98
    out, log = dr.prune_honest_tree(
        tree, frame, values, np.zeros(60), days, days >= 0,
        budget=dr.resolve_scale_budget(60, days), rollback_base="base",
        protect_station_groups=True)
    assert out.condition is None and out.candidate_id == "uniform"
    assert log[-1]["reason"] == "unrepeatable_honest_gain"
    assert log[-1]["details"]["rel_gain"] < .01


@pytest.mark.parametrize("missing", [0, 1, 2])
def test_confirmation_needs_own_dates_even_with_shared_candidate_and_name(missing):
    from types import SimpleNamespace

    blocks = np.repeat(np.arange(5), 8)
    level = np.tile(np.arange(8), 5)
    features = pd.DataFrame({"level": level})
    tree = dr.RegimeNode(node_id="root", condition=dict(feature="level", op="<", threshold=2.5),
        left=dict(node_id="same", candidate_id="a"),
        right=dict(node_id="R", condition=dict(feature="level", op="<", threshold=4.5),
                   left=dict(node_id="bg", candidate_id="base"),
                   right=dict(node_id="same", candidate_id="a")))
    mask = (level <= 4) | (blocks < missing)
    result, rejected = dr._restrict_station_regions(
        tree, features, blocks, mask, "base", SimpleNamespace(min_leaf_samples=3, min_independent_units=2))
    assert tree.right.right.candidate_id == result.left.candidate_id == "a"
    if missing < 2:
        assert result.right.right.candidate_id == "base"
        assert rejected == [dict(leaf=2, group="same", candidate="a", rows=missing*3, independent_units=missing)]
    else:
        assert not rejected and result == tree


def test_collapsed_uniform_cannot_hide_risk_in_an_original_region():
    tree, x, values, days = example()
    # The right region consistently deteriorates while pooled RMSE improves.
    values["a"] = np.where(x.pollutant_level < 9.5, 1., 13.)
    output, audit = dr._guard_frozen_groups(
        dr.RegimeNode(node_id="collapsed", candidate_id="a"), x, values, np.zeros(len(days)),
        days, days < 10, days >= 10, days < 0, "base", "a", .2,
        dr.resolve_scale_budget(len(days), days), {}, original_partition=tree)
    assert output.candidate_id == "base"
    assert audit["uniform_review"]["validation"]["safe"]
    assert "verified_root" not in audit and audit["local_vetoes"][0]["group"] == "R"


def test_collapsed_station_checks_the_final_repaired_predictor_on_old_regions():
    tree, x, values, days = example()
    raw = np.where(x.pollutant_level < 9.5, 1., 13.)
    truth = np.zeros(len(days))
    budget = dr.resolve_scale_budget(len(days), days)

    def screen(est):
        return dr._uniform_region_vetoes(tree, x, est, values["base"], truth,
                                         days, days < 10, days >= 10, days < 0,
                                         budget, .2, "root")

    assert [v["group"] for v in screen(raw)] == ["R"]
    assert screen(values["a"]) == []
    repaired = values["a"].copy()
    repaired[(days >= 10) & (x.pollutant_level >= 9.5)] = 13.
    assert not screen(repaired)[0]["evidence"]["validation"]["safe"]
