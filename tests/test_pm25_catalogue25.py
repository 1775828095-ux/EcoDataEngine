"""Leaf-scoped station catalogue trials and replay of fitted graph weights."""
import numpy as np
import pandas as pd
import pytest

from ecodata.algorithms import dynamic_regime_selection as dr
from ecodata.algorithms.group_optimization import materialize, optimize
from ecodata.desktop.group_graph_trials import GraphTrials, development_feedback


def _split():
    return dr.RegimeNode(node_id="all", candidate_id="bg",
                         condition=dict(feature="pollutant_level", op="<", threshold=1),
                         left=dict(node_id="low", candidate_id="bg"),
                         right=dict(node_id="high", candidate_id="bg"))


def test_daily_graphs_do_not_replace_raw_controls_or_trigger_uniform_retries():
    days = np.arange(120)
    trials = GraphTrials("PM25", "ug/m3", 1, None, [], positive=True)
    trials.local_only = True
    trials.include_controls = lambda _: pytest.fail("local graphs leaked into the control set")
    x = pd.DataFrame({"pollutant_level": days})
    pool = dict(bg=np.ones(120), idw=np.where(days % 2, 0., 2.))
    for allow in (False, True):
        result = development_feedback(x, pool, np.zeros(120), "bg", days[:40][::-1],
                                      dr.resolve_scale_budget(120, days), trials, allow_local=allow)
        assert result["action"] == ("local_search" if allow else "keep")
        assert list(pool) == ["bg", "idw"] and not trials.cache
        if allow:
            np.testing.assert_array_equal(trials.focus_mask, (days < 40) & (days % 2 == 0))
        else:
            assert trials.focus_mask is None


def _optimize(*, late_error=0., probe=False):
    days = np.arange(150)
    low = days % 2 == 0
    panel = pd.DataFrame({"pollutant_level": (~low).astype(int)})
    train, val = days < 60, (days >= 60) & (days < 120)
    extra = (days == 120) if probe else np.zeros(len(days), dtype=bool)
    truth = np.where((days >= 120) & ~extra, late_error, 4.)
    # Both groups use a common graph execution cache. One correction goes in
    # the wrong direction in each group. A global ranking cannot solve this.
    preds = dict(bg=np.full(150, 6.), poor=np.full(150, 12.))
    cache = {"affine": np.where(low, 2., 8.), "offset": np.where(low, 9., 4.5)}
    cache["affine"][120] = 20.
    calls = []

    def trial(entry, features, sample, labels, current, budget):
        assert set(current) == {"bg", "poor"}
        assert np.isnan(labels[~sample]).all()
        assert np.all(sample == (train & (low if entry["group"] == "low" else ~low)))
        calls.append(entry["group"])
        entry["graph_trials"] = [{"key": k, "status": "SCORED"} for k in cache]
        return cache

    trial.local_only = True
    tree, audit = optimize(_split(), panel, preds, truth, days, train, val, "bg",
                           dr.resolve_scale_budget(len(days), days), .01, .5, peak_limit=.2,
                           protect_station_groups=True, graph_trials=trial, discovery_probes=extra)
    assert calls == ["low", "high"]
    return tree, audit, panel, cache


def test_leaf_weights_and_rejection_are_scoped_and_sealed():
    tree, audit, panel, cache = _optimize()
    assert (tree, audit) == _optimize(late_error=1.e7)[:2]
    assert audit["global_candidate"] == "bg"
    low, high = audit["groups"]
    assert low["trial_keys"] == ["pm25_graph_blend_0_0"] and high["trial_keys"] == ["offset"]
    assert low["graph_trials"][1]["leaf_review"]["reason"] == "no_repeatable_direction"
    assert high["graph_trials"][0]["leaf_review"]["reason"] == "no_repeatable_direction"
    assert audit["recipes"][low["selected"]]["weight"] == .5
    replay = dict(bg=np.full(150, 6.), **cache)
    materialize(replay, audit["recipes"], audit["recipes"])
    result, labels = dr.apply_frozen_policy(tree, panel, replay)
    np.testing.assert_array_equal(result[:120], np.tile([4., 4.5], 60))
    assert set(labels) == {low["selected"], high["selected"]}


def test_probe_may_veto_but_cannot_refit_a_graph_or_its_sibling():
    tree, audit, _, _ = _optimize(probe=True)
    low, high = audit["groups"]
    assert low["graph_trials"][0]["leaf_review"]["share"] == .5
    assert low["graph_trials"][0]["leaf_review"]["reason"] == "local_risk"
    assert low["trial_keys"] == [] and not audit["recipes"]
    assert tree.left.candidate_id == "bg"
    assert tree.right.candidate_id == high["selected"] == "offset"
