"""PM2.5 uniform routing: signed support, abstention and frozen replay."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ecodata.algorithms import pm25_direction as direction, pm25_local as pm
from ecodata.algorithms.dynamic_regime_selection import RegimeNode
from ecodata.desktop.paired_regimes import apply_delivery_policy


def test_dates_are_not_rows_and_evidence_is_bounded():
    days = np.repeat(np.arange(29), 2)
    x = np.full(len(days), 20.)
    assert direction.fit(x, x + 1, x - 1, days) is None
    gap = np.tile([-2., -1., 1., 2.], 15)
    x = np.full(len(gap), 20.)
    model = direction.fit(x, x + gap, x + 2 * gap, np.arange(len(x)))
    assert model["dates"] == 60
    q = np.full(6, 20.)
    live = q + [-2., 2., -1., 1., 0., 200.]
    proposal = q + [1., 1., -.1, -.2, .4, 1.]
    out = direction.apply(model, q, proposal, live, .05, .15)
    assert out[0] == out[3] == out[4] == 20.
    assert 20.05 < out[1] <= 21. and out[2] == proposal[2]
    assert out[5] == out[1]


def test_no_missing_live_or_malformed_rule_can_release_a_limit():
    x = np.ones(3)
    recipe = dict(limit=.2, share=.15, direction=dict(
        center=[0., 0.], span=[1., 1.], beta=[2., 0., 0.], error=[-.1, .1]))
    with pytest.raises(ValueError, match="Missing"):
        pm.limit_shift(x, x + 1, recipe)
    np.testing.assert_allclose(pm.limit_shift(x, x + 1, recipe, x - .5), 1.2)
    for key, bad in [("span", [1., 0.]), ("beta", [np.inf, 0., 1.]), ("error", [1., -1.])]:
        wrong = dict(recipe, direction=dict(recipe["direction"], **{key: bad}))
        with pytest.raises(ValueError):
            pm.limit_shift(x, x + 1, wrong, x + 2)


def _run(last, *, valid=True, live_available=True):
    days = np.arange(120)
    x = 10. + days % 2
    live = x + np.where(days % 3, 3., -3.)
    truth = x + (live - x)
    truth[60:90] = truth[60:90] if valid else x[60:90]
    truth[90:] = last
    feats = pd.DataFrame({"pollutant_level": x})
    source = pm.PREFIX + pm.RATIO
    values = {pm.BASE: x, source: x + .5}
    calibration = dict(limit=.12)
    if live_available:
        calibration.update(live="idw", series=live, paired_training=True)
    (tree, recipes, _), _ = pm.guard_quiet_periods(
        RegimeNode(node_id="root", candidate_id=source), feats, values, truth, days,
        days < 60, calibration, .2, .01, .5,
        SimpleNamespace(min_leaf_samples=6, min_independent_units=2),
        (days >= 60) & (days < 90), days < 0, uniform_only=True)
    return tree.candidate_id, recipes, values, live


def test_sealed_targets_do_not_choose_a_model_and_validation_can_veto():
    key, recipes, values, live = _run(np.nan)
    assert recipes and recipes == _run(1000.)[1]
    assert "direction" in recipes[key]
    assert _run(np.nan, valid=False)[:2] == (pm.BASE, {})
    assert all("direction" not in r for r in _run(np.nan, live_available=False)[1].values())
    # Reconstruct using the actual upstream bounded prediction, without labels.
    x = values[pm.BASE]
    state = dict(method=pm.METHOD, scale=4., upper=20., parents=["idw", pm.RATIO],
                 verified_idw_source="idw")
    raw = {pm.BASE: x, pm.RATIO: x + 2., "idw": live}
    report = dict(pm25_state=state, frozen_tree=dict(node_id="root", candidate_id=key),
                  group_optimization=dict(recipes=recipes))
    saved = json.loads(json.dumps(report, sort_keys=True))
    dates = pd.date_range("2020-01-01", periods=len(x))
    for s in (slice(None), slice(0, 11), slice(11, 120)):
        result, _ = apply_delivery_policy(saved, pd.DataFrame({"background": x[s]}),
                                          {k: v[s] for k, v in raw.items()}, dates[s])
        np.testing.assert_allclose(result, values[key][s])


@pytest.mark.parametrize("budget,step", [("residual", .15), ("agreement", .3),
                                         ("corroborated_ratio", .5)])
def test_frozen_support_never_reverses_or_enlarges_upstream_step(budget, step):
    x = np.full(4, 12.)
    live = x + np.array([2., -2., 5., 0.])
    model = dict(budget=budget, center=[0., 0.], span=[1., 1.],
                 beta=[2., 0., 0.], error=[-1., 1.])
    expected = x + [step, .1, 0., .1]
    out = direction.apply(model, x, x + [.5, .5, -.5, .5], live, .1, .15)
    np.testing.assert_allclose(out, expected)
    with pytest.raises(ValueError, match="direction budget"):
        direction.apply(dict(model, budget="unknown"), x, x + .1, live, .1, .15)


def test_only_a_verified_spatial_pair_can_use_the_agreement_budget():
    days = np.arange(120)
    x = np.full(120, 10.)
    truth = x + 2.
    values = {pm.BASE: x, "repair": x + .2}
    calibration = dict(limit=.1, live="idw", series=x + 1., paired_training=True)
    for partner in (pm.PREFIX + "idw", "unrelated"):
        upstream = {"repair": dict(operation="pm25.agreement",
                                   parents=[pm.BASE, pm.PREFIX + pm.RATIO, partner])}
        (policy, recipes, _), _ = pm.guard_quiet_periods(
            RegimeNode(node_id="root", candidate_id="repair"),
            pd.DataFrame({"pollutant_level": x}), dict(values), truth, days,
            days < 60, calibration, .2, .01, .5,
            SimpleNamespace(min_leaf_samples=6, min_independent_units=2),
            (days >= 60) & (days < 90), days < 0, uniform_only=True, upstream=upstream)
        spec = recipes[policy.candidate_id]
        if partner == "unrelated":
            assert "direction" not in spec and len(spec["parents"]) == 2
        else:
            assert spec["direction"]["budget"] == "agreement"
            assert spec["parents"] == [pm.BASE, "repair", "idw"]


def test_temporal_calibration_excludes_overlapping_fit_days():
    days = np.arange(45)
    x = np.full(45, 10.)
    with pytest.raises(ValueError, match="Overlapping"):
        direction.fit(x, x + 1, x + 2, days, training=(x, x + 1, x + 2, days))
    model = direction.fit(x, x + 1, x + 2, days, training=(x, x + 1, x + 2, days - 45))
    assert model["dates"] == 90
    with pytest.raises(ValueError):
        direction.apply(dict(model, typical_level=np.nan), x, x + .1, x + 1., .2, .15)


def test_only_historical_shift_needs_an_additional_low_level_guard():
    x = np.array([1., 1., 1., 10.])
    live = x + [-.1, .03, .4, .4]
    proposed = x + .4
    model = dict(center=[0., 0.], span=[1., 1.], beta=[1., 0., 0.],
                 typical_level=10., error=[0., 0.])
    a = direction.apply(dict(model, budget="quiet_history"), x, proposed, live, .2, .15)
    b = direction.apply(dict(model, budget="agreement"), x, proposed, live, .2, .15)
    np.testing.assert_allclose(a - x, [.02, .03, .2, .2])
    np.testing.assert_allclose(b - x, [.2] * 4)


def test_rejected_spatial_correction_cannot_survive_in_an_unbounded_pruned_root():
    days = np.arange(120)
    x = np.full(120, 10.)
    truth = x + 1.
    truth[[2, 4, 6]] = 9.
    truth[60:90] = x[60:90]
    key = pm.PREFIX + "idw"
    tree = RegimeNode(node_id="root", candidate_id=key, reason="uniform_revalidated")
    (policy, recipes, _), detail = pm.guard_quiet_periods(
        tree, pd.DataFrame({"pollutant_level": x}), {pm.BASE: x, key: x + .3}, truth, days,
        days < 60, dict(limit=.1, live="idw", series=x + 1., paired_training=True),
        .2, .01, .5, SimpleNamespace(min_leaf_samples=6, min_independent_units=2),
        (days >= 60) & (days < 90), days < 0, uniform_only=False)
    assert detail["groups"][0]["checks"]["development"]["passed"]
    assert not detail["groups"][0]["checks"]["validation"]["passed"]
    assert policy.candidate_id == pm.BASE and not recipes


def test_direction_requires_both_periods_and_counts_repeated_hours_once():
    x = np.full(32, 12.)
    days = np.arange(32)
    fit = (x, x - .5, x - 1., days)
    assert direction.sustained_agreement(fit, x, x - .3, days + 32)
    assert not direction.sustained_agreement(fit, x, x + .3, days + 32)
    assert not direction.sustained_agreement((x, x + 1., x - 1., days), x, x - .3, days + 32)
    many = np.r_[days, np.repeat(0, 100)]
    donor = x - .3
    donor[0] = x[0] + 2.
    assert direction.sustained_agreement(fit, x[many], donor[many], many + 32)
