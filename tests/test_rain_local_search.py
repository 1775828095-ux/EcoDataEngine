"""Synthetic rain panels. Validation may veto a choice, sealed data may not change it."""
import numpy as np
import pandas as pd
import pytest

from ecodata.algorithms import dynamic_regime_selection as dr
from ecodata.algorithms.group_optimization import optimize
from ecodata.algorithms.rain_regimes import GATED, SHRUNK


POLICY = {"absolute": .05}


def split():
    return dr.RegimeNode(node_id="all", candidate_id="base",
                         condition=dict(feature="band", op="<", threshold=1),
                         left=dict(node_id="left", candidate_id="base"),
                         right=dict(node_id="right", candidate_id="base"))


@pytest.mark.parametrize("alternative", [False, True])
def test_probe_only_harm_is_repaired_without_changing_the_supported_sibling(alternative):
    days = np.arange(100)
    left = days % 2 == 0
    x = pd.DataFrame(dict(band=(~left).astype(int)))
    p = {"base": np.full(100, 10.), "risk": np.where(left, 1., 20.),
         "good": np.where(left, 20., 1.)}
    p["risk"][80] = 30.
    if alternative:
        p[SHRUNK] = np.where(left, 5., 20.)
    node, audit = optimize(split(), x, p, np.zeros(100), days, days < 40, (days >= 40) & (days < 80),
                           "base", dr.resolve_scale_budget(100, days), .01, .5,
                           peak_limit=.2, rain_local_search=POLICY, discovery_probes=days == 80)
    assert audit["local_repair"]
    assert audit["repair_comparison"]["risk_groups"][0]["triggers"] == ["development"]
    assert node.left.candidate_id == (SHRUNK if alternative else "base")
    assert node.right.candidate_id == "good"
    assert "replaces" not in audit["groups"][1]
    assert audit["groups"][0]["discovery"] == 20


def test_two_equal_children_retain_their_decision_without_skipping_validation():
    days = np.arange(60)
    x = pd.DataFrame(dict(band=days // 20))
    tree = split()
    tree.left = dr.RegimeNode(node_id="nested", candidate_id="base",
                              condition=dict(feature="band", op="<", threshold=.5),
                              left=dict(node_id="a", candidate_id=GATED, reason="verified_safe_substitute"),
                              right=dict(node_id="b", candidate_id=GATED, reason="verified_safe_substitute"))
    tree.condition.threshold = 2
    tree.right.candidate_id = SHRUNK
    p = {"base": np.full(60, 10.), GATED: np.ones(60), SHRUNK: np.ones(60)}

    def prune(mask):
        return dr.prune_honest_tree(tree, x, p, np.zeros(60), days, mask,
                                    budget=dr.resolve_scale_budget(60, days),
                                    rollback_base="base", rain_local_search=POLICY)

    pruned, entries = prune(days >= 0)
    assert entries[0]["reason"] == "same_winner_no_split_need"
    assert pruned.left.candidate_id == GATED and pruned.right.candidate_id == SHRUNK
    assert prune(days < 42)[1][-1]["reason"] == "insufficient_independent_units"
    p[GATED][:] = 20.
    assert prune(days >= 0)[1][-1]["reason"] == "unrepeatable_honest_gain"


@pytest.mark.parametrize("validation_failure", [False, True])
def test_frozen_uniform_uses_safe_development_winner_and_no_validation_reranking(validation_failure):
    days = np.arange(180)
    x = pd.DataFrame(dict(band=np.ones(180)))
    sealed = days >= 120
    panels = dr.split_honest_blocks(days, confirmation_mask=sealed)
    spike = panels["honest_validation" if validation_failure else "discovery"]
    p = {"base": np.full(180, 10.), "spike": np.zeros(180), SHRUNK: np.full(180, 5.)}
    p["spike"][np.flatnonzero(spike)[0]] = 25.
    truth = np.zeros(180)

    def run():
        return dr.run_dynamic_regime_workflow(x, p, truth, days, baseline_id="base",
            confirmation_mask=sealed, independent_groups=True, local_peak_limit=.2,
            rain_local_search=POLICY)

    result = run()
    assert result["global_best_candidate"] == "spike"
    assert result["frozen_uniform_candidate"] == (None if validation_failure else SHRUNK)
    assert result["frozen_tree"]["candidate_id"] == ("base" if validation_failure else SHRUNK)
    truth[sealed] = 10.
    changed = run()
    assert result["frozen_tree"] == changed["frozen_tree"]
    assert result["freeze_review"] == changed["freeze_review"]


def test_only_one_group_was_supplemented_and_only_one_group_appears_in_confirmation(monkeypatch):
    days = np.arange(180)
    sealed = days >= 120
    band = np.where(sealed, 0, days % 2)
    x = pd.DataFrame(dict(band=band))
    p = {"base": np.full(180, 10.), GATED: np.where(band, 20., 1.), SHRUNK: np.where(band, 1., 20.)}
    discovery = dr.split_honest_blocks(days, confirmation_mask=sealed)["discovery"]
    pilot = discovery.copy()
    pilot[np.flatnonzero(discovery & (band == 0))[:6]] = False
    monkeypatch.setattr(dr, "sample_group", lambda *args: (np.flatnonzero(args[4]), {}))
    monkeypatch.setattr(dr, "_expand_discovery", lambda *args: discovery)
    result = dr.run_dynamic_regime_workflow(x, p, np.zeros(180), days, baseline_id="base",
        proposed_tree=split(), confirmation_mask=sealed, independent_groups=True, local_peak_limit=.2,
        adaptive_sampling=True, discovery_sample=pilot, rain_local_search=POLICY)
    assert result["supplement_rows"] == 6
    assert result["frozen_tree"]["right"]["candidate_id"] == SHRUNK
    assert result["active_candidates_on_confirmation"] == [GATED]
    assert result["frozen_uniform_candidate"] is None


def test_shared_safe_replacement_gets_pooled_validation_before_confirmation():
    days = np.arange(180)
    x = pd.DataFrame(dict(band=days % 2))
    sealed = days >= 120
    val = dr.split_honest_blocks(days, confirmation_mask=sealed)["honest_validation"]
    p = {"base": np.full(180, 10.), "old": np.where(val, 6., 1.), SHRUNK: np.full(180, 5.)}
    for i in (0, 1):
        p["old"][np.flatnonzero(val & (days % 2 == i))[0]] = 15.
    result = dr.run_dynamic_regime_workflow(x, p, np.zeros(180), days, baseline_id="base",
        proposed_tree=split(), confirmation_mask=sealed, independent_groups=True, local_peak_limit=.2,
        rain_local_search=POLICY)
    assert result["global_best_candidate"] == "old"
    assert all(row["reason"] == "verified_safe_substitute" for row in result["group_optimization"]["groups"])
    assert result["freeze_review"]["uniform_search"]["validation"]["safe"]
    assert result["frozen_uniform_candidate"] == SHRUNK
    assert result["frozen_tree"]["condition"] is None


def test_rejected_replacement_does_not_revive_a_shared_unsafe_parent():
    days = np.repeat(np.arange(40), 2)
    x = pd.DataFrame(dict(band=np.tile([0, 1], 40)))
    p = {"base": np.full(80, 10.), "shared": np.tile([0., 1.], 40)}
    p["shared"][40] = 25.
    fitted, log = optimize(split(), x, p, np.zeros(80), days, days < 20, days >= 20, "base",
                           dr.resolve_scale_budget(80, days), .01, .5,
                           peak_limit=.2, rain_local_search=POLICY)
    audit = log["repair_comparison"]
    assert audit["block_win_fraction"] < .5 and audit["decision"] == "local_veto"
    assert audit["rollback_review"]["safe"] and audit["rollback_review"]["block_win_fraction"] >= .5
    assert fitted.left.candidate_id == "base" and fitted.right.candidate_id == "shared"


def test_sparse_background_does_not_dilute_or_qualify_its_sibling():
    days = np.arange(32)
    x = pd.DataFrame(dict(band=(days >= 2).astype(int)))
    tree = split()
    tree.left.reason = "local_baseline_fallback"
    tree.right.candidate_id = "verified"
    p = dict(base=np.where(days < 2, 1.e3, 10.), verified=np.ones(32))

    def prune():
        return dr.prune_honest_tree(tree, x, p, np.zeros(32), days, days >= 0,
            budget=dr.resolve_scale_budget(len(days), days), rollback_base="base",
            rain_local_search=POLICY)

    kept, log = prune()
    assert log[0]["reason"] == "sparse_branch_kept_at_baseline"
    assert (kept.left.candidate_id, kept.right.candidate_id) == ("base", "verified")
    # A sparse enhanced branch never inherits the sibling's support.
    tree.left.candidate_id = "verified"
    assert prune()[1][0]["reason"] == "insufficient_independent_units"
    tree.left.candidate_id = "base"
    p["verified"][2:] = 10.
    assert prune()[1][-1]["reason"] == "unrepeatable_honest_gain"


def test_uniform_backup_screens_every_original_group_before_ranking():
    days = np.arange(180)
    x = pd.DataFrame(dict(band=days % 2))
    sealed = days >= 120
    val = dr.split_honest_blocks(days, confirmation_mask=sealed)["honest_validation"]
    p = dict(base=np.full(180, 10.), misleading=np.where(days % 2, 10.1, .1),
             safe=np.full(180, 8.), spike=np.ones(180))
    p["spike"][np.flatnonzero(val)[0]] = 20.
    y = np.zeros(180)

    def run():
        return dr.run_dynamic_regime_workflow(x, p, y, days, baseline_id="base",
            proposed_tree=split(), confirmation_mask=sealed, independent_groups=True, local_peak_limit=.2,
            rain_local_search=POLICY)
    report = run()
    assert report["development_uniform_candidate"] == "safe"
    review = report["development_uniform_review"]
    causes = {c["candidate"]: c["reason"] for c in review["candidates"]}
    assert causes["misleading"] == "regional_risk_or_support"
    assert causes["spike"] == "population_risk_or_support"
    y[sealed] = 30.
    assert run()["development_uniform_review"] == review


def test_uniform_review_distinguishes_isolated_loss_magnitude_before_rmse():
    from ecodata.algorithms.group_optimization import development_uniform_review
    days = pd.date_range("2002-03-01", periods=40).strftime("%Y-%m-%d").to_numpy()
    development = np.arange(40) < 20
    p = dict(base=np.full(40, 10.), large=np.ones(40), small=np.full(40, 2.))
    p["large"][0] = 13.5
    p["small"][0] = 12.3
    selected, review = development_uniform_review(
        p, list(p), np.zeros(40), days, development, ~development, np.zeros(40, bool),
        [("all", np.ones(40, bool))], "base", dr.resolve_scale_budget(40, days), .2, POLICY, .01, .5)
    assert all(c["eligible"] for c in review["candidates"])
    assert selected == "small"


def test_graph_trials_are_development_only_and_scoped_to_the_requesting_leaf():
    days = np.arange(180)
    band = days % 2
    x = pd.DataFrame(dict(band=band))
    sealed = days >= 120
    d = dr.split_honest_blocks(days, confirmation_mask=sealed)["discovery"]
    calls = []
    p = dict(base=np.full(180, 10.), unusable=np.full(180, 20.))

    def trials(entry, features, train, truth, current, budget):
        group = entry["group"]
        calls.append(group)
        assert set(current) == {"base", "unusable"}
        assert set(entry["graph_rmse"]) == set(current) and entry["failures"] == train.sum()
        assert entry["compared"] == "unusable"
        np.testing.assert_array_equal(train, d & (band == int(group == "right")))
        assert np.isnan(truth[~train]).all()
        entry["graph_trials"] = [dict(key=group, status="SCORED")]
        return {group: np.where(band == int(group == "right"), 1., 25.)}

    trials.focus_mask = band == 1
    report = dr.run_dynamic_regime_workflow(x, p, np.zeros(180), days, baseline_id="base",
        proposed_tree=split(), confirmation_mask=sealed, independent_groups=True, local_peak_limit=.2,
        rain_local_search=POLICY, graph_trials=trials)
    assert calls == ["right", "left"]
    assert p.keys() == {"base", "unusable", "left", "right"}
    for item in report["group_optimization"]["groups"]:
        assert item["trial_keys"] == [item["group"]]
        assert item["trial_regressions"] == item["discovery"]
        assert item["trial_compared"] == "unusable"
        assert item["graph_trials"][0]["status"] == "SCORED"
        assert item["selected"] == item["group"]
    assert report["development_uniform_candidate"] is None
    assert report["verdict"] == "DYNAMIC_VALIDATED"
    np.testing.assert_array_equal(dr.apply_frozen_policy(report["frozen_tree"], x, p)[0], np.ones(180))


def test_validation_regression_alone_does_not_request_new_graphs():
    days = np.arange(180)
    x = pd.DataFrame(dict(band=days % 2))
    sealed = days >= 120
    val = dr.split_honest_blocks(days, confirmation_mask=sealed)["honest_validation"]
    p = dict(base=np.full(180, 10.), candidate=np.where(val, 30., 1.))
    dr.run_dynamic_regime_workflow(x, p, np.zeros(180), days, baseline_id="base",
        proposed_tree=split(), confirmation_mask=sealed, independent_groups=True, local_peak_limit=.2,
        rain_local_search=POLICY, graph_trials=lambda *args: pytest.fail("post-validation retry"))
