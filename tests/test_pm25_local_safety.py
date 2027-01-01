"""PM2.5 automatic groups: discovery selection, local safety, and sealed replay."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ecodata.algorithms import pm25_local as pm
from ecodata.algorithms.dynamic_regime_selection import RegimeNode
from ecodata.algorithms.group_optimization import optimize
from ecodata.desktop.paired_regimes import apply_delivery_policy

BUDGET = SimpleNamespace(min_leaf_samples=6, min_independent_units=2)


def tree():
    return RegimeNode(node_id="root", condition=dict(feature="pollutant_level", op="<=", threshold=.5),
                      left=dict(node_id="low", candidate_id="existing"),
                      right=dict(node_id="high", candidate_id="existing"))


def test_sparse_siblings_pool_before_fit_without_touching_supported_groups():
    d = np.arange(28)
    feat = pd.DataFrame({"pollutant_level": d % 2})
    fitted, receipt = pm.pool_sparse_siblings(tree(), feat, d, d < 20, d >= 20, BUDGET)
    assert fitted.condition is None and fitted.candidate_id == pm.BASE
    assert receipt == [dict(group="root", discovery=[10, 10], validation=[4, 4])]
    for dates, cutoff in [(d, 16), (d, 17), (np.minimum(d, 20), 20)]:
        retained, receipt = pm.pool_sparse_siblings(tree(), feat, dates, d < cutoff, d >= cutoff, BUDGET)
        assert retained == tree() and not receipt


def test_directional_inputs_require_verified_source_and_consistent_fit():
    x = np.full(28, 10.)
    y = np.where(np.arange(28) < 7, 9., 6.)
    fit = pm.training_guard(x, y, np.arange(28), .2)
    assert fit["quiet_date_limit"] == pytest.approx(.2)
    assert not pm.supported_sources(fit)
    fit.update(verified_idw_source="idw", use_live_ratio=True)
    data = {pm.BASE: x, "idw": np.where(np.arange(28) % 2, 7., 11.), pm.RATIO: x*.7}
    pm.extend_supported(fit, data)
    np.testing.assert_array_equal(data[pm.SUPPORTED_IDW][:2], [10., 9.])
    np.testing.assert_array_equal(data[pm.SUPPORTED_RATIO][:2], [10., 7.])
    y[-1] = 10.1
    fit.update(pm.training_guard(x, y, np.arange(28), .2))
    assert not pm.supported_sources(fit)


def test_observed_spatial_skill_must_repeat_on_training_days():
    d = np.arange(28)
    x = np.full(28, 10.)
    assert pm.spatial_evidence(x, x+1., x+2., d, .2)
    assert not pm.spatial_evidence(x, x+1., x+2., d//2, .2)
    assert not pm.spatial_evidence(x, x+np.where(d < 14, 1., -1.), x+2., d, .2)
    assert not pm.spatial_evidence(x, x+np.where(d == 2, -1., 1.), x+2., d, .2)


def test_peak_weight_is_not_fitted_to_validation_or_veto_probes():
    d = np.arange(82)
    x = np.full(len(d), 10.)
    features = pd.DataFrame({"pollutant_level": d % 2})
    shares = []
    for bad_date in (None, 60, 80):
        y = x + 1.
        if bad_date is not None:
            y[bad_date] = 10.
        values = {pm.BASE: x, "existing": x + .1}
        _, report = optimize(
            tree(), features, values, y, d, d < 48, (d >= 48) & (d < 80), pm.BASE,
            BUDGET, .01, .5, peak_limit=.2, protect_station_groups=True, discovery_probes=d >= 80,
            station_anchors={pm.SUPPORTED_IDW: x+2.})
        low, high = report["groups"]
        offer, = low["specialist_trials"].values()
        shares.append(offer["share"])
        if bad_date == 80:
            assert offer["reason"] == "local_risk"
        assert high["selected"].startswith("pm25_pooled/")
    assert shares == [.5, .5, .5]


def test_quiet_limit_does_not_replace_an_unaffected_leaf_or_learn_sealed_values():
    d = np.arange(100)
    feat = pd.DataFrame({"pollutant_level": d % 2})
    x = np.full(100, 10.)
    y = x + 2.
    y[[0, 2]] = 9.
    y[80:] = np.nan
    predictions = {pm.BASE: x, "existing": x + .3}
    (policy, recipes, changes), detail = pm.guard_quiet_periods(
        tree(), feat, predictions, y, d, d < 48, dict(limit=.12), .2, .01, .5,
        BUDGET, (d >= 48) & (d < 80), d < 0)
    assert detail["adverse_dates"] == 2
    assert len(changes) == 1 and changes[0]["leaf"] == 0
    assert policy.right.candidate_id == "existing"
    assert policy.left.reason == "quiet_limit_verified"
    assert recipes[policy.left.candidate_id]["limit"] == .12
    np.testing.assert_allclose(predictions[policy.left.candidate_id], 10.12)


def test_quiet_recipe_and_anchored_blend_replay_on_unlabelled_chunks():
    anchor = pm.SUPPORTED_RATIO
    state = dict(method=pm.METHOD, scale=2., upper=20., parents=["idw", pm.RATIO],
                 verified_idw_source="idw", persistent_direction=-1, directional_limit=.5, use_live_ratio=True)
    report = dict(pm25_state=state, frozen_tree=dict(node_id="root", candidate_id="a"),
                  group_optimization=dict(recipes={
                      "z": dict(operation="spatial.blend", parents=[pm.BASE, anchor], weight=.5),
                      "a": dict(operation="pm25.quiet_limit", parents=[pm.BASE, "z", "idw"],
                                limit=.2, share=.15, conflicts_only=False)}))
    saved = json.loads(json.dumps(report, sort_keys=True))
    x = np.full(4, 10.)
    raw = {pm.BASE: x, pm.RATIO: x-2., "idw": np.array([8., 12., 9.5, 4.])}
    dates = pd.date_range("2020-01-01", periods=4)
    for s in (slice(None), slice(0, 2), slice(2, 4)):
        result, _ = apply_delivery_policy(saved, pd.DataFrame({"background": x[s]}),
                                          {key: v[s] for key, v in raw.items()}, dates[s])
        np.testing.assert_allclose(result, np.array([9.7, 10., 9.8, 9.1])[s])
    assert set(raw) == {pm.BASE, pm.RATIO, "idw"}
    with pytest.raises(ValueError):
        pm.limit_shift(x, x-1, {"limit": -.1})
    np.testing.assert_allclose(pm.limit_shift(x, x-1., dict(limit=.2, share=.15, conflicts_only=True),
                                              raw["idw"]), [9., 9.8, 9., 9.])


def test_hourly_leaf_risks_do_not_cancel_or_spill_over_on_the_same_dates():
    hours = np.arange(132)
    d = hours // 2
    feat = pd.DataFrame({"pollutant_level": hours % 2})
    x = np.full(len(hours), 10.)
    y = x + 2.
    y[[0, 2]] = 9.
    values = {pm.BASE: x, "existing": x + .3}
    (policy, _, changes), detail = pm.guard_quiet_periods(
        tree(), feat, values, y, d, d < 48, dict(limit=.12), .2, .01, .5,
        BUDGET, d >= 48, d < 0)
    assert detail["adverse_dates"] == 2
    assert [c["leaf"] for c in changes] == [0]
    assert policy.right.candidate_id == "existing"


def test_corroboration_uses_model_correction_share_separately_from_scoring():
    base = np.array([7., 7.])
    limit = dict(limit=.23, share=pm.CORRECTION_SHARE)
    live = np.array([8.2, 9.])
    np.testing.assert_allclose(pm.limit_shift(base, base + .5, limit, live), [7.23, 7.3])


def test_supported_leaf_is_not_throttled_by_an_unrelated_outlier():
    d = np.arange(80)
    x = np.full(80, 10.)
    y = np.where(d % 2, 11., 10.)
    feat = pd.DataFrame({"pollutant_level": d % 2})
    values = {pm.BASE: x, "existing": x + .1}
    _, report = optimize(tree(), feat, values, y, d, d < 48, d >= 48, pm.BASE, BUDGET,
                         .01, .5, peak_limit=.2, protect_station_groups=True,
                         station_anchors={pm.SUPPORTED_IDW: x+2.})
    low, high = report["groups"]
    assert high["selected"].startswith("pm25_local_")
    # The pooled share is constrained by the other leaf. This leaf covers
    # half the dates, so it receives half the extra local correction.
    share = high["specialist_trials"][high["selected"]]["share"]
    assert .25 < share < .5
    assert low["selected"] == pm.BASE


def test_weak_station_preserves_the_good_leaf_except_for_live_disagreement():
    d = np.arange(80)
    feat = pd.DataFrame({"pollutant_level": d % 2})
    x = np.full(len(d), 10.)
    y = np.where(d % 2, 30., 11.)
    chosen = tree()
    chosen.left.candidate_id = pm.PREFIX + pm.RATIO
    chosen.right.candidate_id = pm.BASE
    values = {pm.BASE: x, chosen.left.candidate_id: x+.4}
    calibration = dict(limit=.12, live="idw", series=np.where(d % 4, 11., 9.))
    args = (chosen, feat, values, y, d, d < 48, calibration, .2, .01, .5, BUDGET, d >= 48, d < 0)
    result, detail = pm.guard_quiet_periods(*args)
    assert detail["reason"] == "weak_gain" and result is None
    calibration["paired_training"] = True
    (policy, recipes, _), _ = pm.guard_quiet_periods(*args)
    key = policy.left.candidate_id
    assert recipes[key]["conflicts_only"] and policy.right.candidate_id == pm.BASE
    np.testing.assert_allclose(values[key][::2][:2], [10.12, 10.4])


def test_final_method_trace_follows_supported_ratio_and_retains_the_live_input():
    from ecodata.desktop.result_summary import station_group_delivery
    from ecodata.desktop.output_review import plan_name

    report = dict(pm25_state=dict(verified_idw_source="idw"), candidate_graph_key="idw",
                  deployed_candidate_counts={"bounded": 12, pm.BASE: 3}, confirmation_metrics={},
                  reference_basis="paired", group_optimization=dict(recipes={
                      "anchored": dict(operation="spatial.blend", parents=[pm.BASE, pm.SUPPORTED_RATIO], weight=.6),
                      "bounded": dict(operation="pm25.quiet_limit", parents=[pm.BASE, "anchored"], limit=.12)}))
    summary = station_group_delivery(report, {}, "regime_product.nc")
    assert summary["family"] == "MULTISOURCE"
    assert summary["steps"] == ["spatial.idw", pm.RATIO, pm.SUPPORTED_RATIO, "spatial.blend", "pm25.quiet_limit"]
    assert "pm25." not in plan_name(summary["steps"], summary["family"])


def test_split_thresholds_keep_using_features_after_a_valid_first_cut():
    days = np.arange(80)
    gap = days % 4
    frame = pd.DataFrame({"pm25_source_gap": gap})
    observed = np.where(gap <= 1, 10., 20.)
    predictions = {pm.BASE: np.full(80, 30.), "low": np.full(80, 10.), "high": np.full(80, 20.)}
    budget = SimpleNamespace(max_depth=2, min_independent_units=2, min_leaf_samples=6)
    log = {}
    tree = pm.propose_split(frame, predictions, observed, days, budget, gates=(.01, .5, .2), diagnostics=log)
    # The first quartile is useful, but the median separates the regimes exactly.
    assert log["cuts"] == 3
    assert tree["condition"] == dict(feature="pm25_source_gap", op="<=", threshold=1.5)
    result = np.where(gap <= tree["condition"]["threshold"], predictions[tree["left"]["candidate_id"]],
                      predictions[tree["right"]["candidate_id"]])
    np.testing.assert_equal(result, observed)
