"""Directional support for the PM2.5 live + historical specialist."""

import json

import numpy as np
import pandas as pd
import pytest

from ecodata.algorithms import pm25_local as pm
from ecodata.algorithms.group_optimization import materialize
from ecodata.desktop.paired_regimes import apply_delivery_policy


def _fit(sign=1):
    days = np.arange(60)
    base = 20. + days % 5
    large = days % 2 == 1
    # Both donor signals point the same way. A small gap has the wrong
    # direction throughout training, but the overall bias agrees with it.
    live = base + sign * np.where(large, 2., 1.)
    truth = base + sign * np.where(large, 2., -1.)
    state = pm.fit(base, truth, days, policy="stable")
    state.update(verified_idw_source="idw", parents=["idw"], local_specialists=True,
                 repair_sources=pm.fit_repair_sources(base, truth, np.mean(truth - base)))
    recipes = pm.specialist_recipes(state, training=(base, live, truth, days))
    return state, recipes


@pytest.mark.parametrize("sign", [-1, 1])
def test_consensus_rejects_a_shared_bias_and_replays_the_retained_signal(sign):
    state, recipes = _fit(sign)
    key, = recipes
    assert recipes[key]["parents"] == [pm.BASE, pm.PREFIX + "idw", pm.PREFIX + "source_affine", "idw"]
    assert recipes[key]["direction"]["dates"] == 60
    base = np.full(6, 21.)
    raw = {pm.BASE: base, "idw": base + sign * np.array([1., 2., -1., 2., 0., 1.])}
    values = dict(raw)
    pm.extend(state, values)
    previous = pm.specialist_recipes(state)
    materialize(values, previous, [key])
    old = values[key]
    assert np.all(sign * (old[[0, 1]] - base[[0, 1]]) > 0)
    materialize(values, recipes, [key])
    expected = np.where([False, True, False, True, False, False], old, base)
    np.testing.assert_array_equal(values[key], expected)

    report = dict(pm25_state=state, frozen_tree=dict(node_id="root", candidate_id=key),
                  group_optimization=dict(recipes=recipes))
    saved = json.loads(json.dumps(report, sort_keys=True))
    clock = pd.date_range("2025-01-01", periods=len(base))
    for start in (0, 3):
        sl = slice(start, start + 3)
        actual, _ = apply_delivery_policy(saved, pd.DataFrame({"background": base[sl]}),
                                          {k: v[sl] for k, v in raw.items()}, clock[sl])
        np.testing.assert_array_equal(actual, expected[sl])


def test_same_direction_cannot_justify_overshooting_the_fitted_residual():
    base = np.array([10., 10.])
    direction = {"center": [10., 1.], "span": [1., 1.], "beta": [.125, 0., 0.]}
    result = pm.agreement(base, base + .5, base + [.25, .125], base + 1., direction=direction)
    # A tie on expected squared error stays unchanged, a supported step survives.
    np.testing.assert_array_equal(result, [10., 10.125])


def test_incomplete_consensus_cannot_bypass_the_fitted_direction():
    _, recipes = _fit()
    key, = recipes
    spec = recipes[key]
    values = {parent: np.ones(4) for parent in spec["parents"]}
    values["idw"] = np.ones(3)
    with pytest.raises(ValueError, match="consensus"):
        materialize(values, recipes, [key])
    values["idw"] = np.ones(4)
    with pytest.raises(ValueError, match="consensus"):
        materialize(values, {key: dict(spec, parents=spec["parents"][:-1])}, [key])
    with pytest.raises(ValueError, match="consensus"):
        materialize(values, {key: dict(spec, direction=None)}, [key])


def test_minimum_support_is_measured_in_dates_and_not_hourly_repeats():
    state, _ = _fit()
    values = np.full(120, 10.)
    days = np.repeat(np.arange(10), 12)
    training = (values, values + 1., values + .5, days)
    assert pm.specialist_recipes(state, training=training) == pm.specialist_recipes(state)
    with pytest.raises(ValueError, match="training pairs"):
        pm.specialist_recipes(state, training=(*training[:3], days[:-1]))


def test_pruned_consensus_must_face_uniform_limits_and_validation():
    from ecodata.algorithms.dynamic_regime_selection import RegimeNode, resolve_scale_budget

    days = np.arange(120)
    base = 10. + days % 4
    donor = base + 1.
    key = "pm25.spatial_consensus"
    tree = RegimeNode(node_id="root", candidate_id=key)
    train, val = days < 60, (days >= 60) & (days < 90)
    state = dict(live="idw", series=donor, limit=.15, paired_training=True,
                 direction_fit=(base[:40], donor[:40], donor[:40], days[:40] - 40))

    def run(observations):
        values = {pm.BASE: base, key: base + .18}
        result, log = pm.guard_quiet_periods(
            tree, pd.DataFrame({"background": base}), values, observations, days,
            train, state, .20, .01, .5, resolve_scale_budget(len(days), days), val,
            np.zeros(len(days), dtype=bool))
        assert log["station_wide_consensus"]
        return result

    observations = donor.copy()
    observations[~(train | val)] = np.nan
    frozen, recipes, _ = run(observations)
    rule = recipes[frozen.candidate_id]
    assert rule["share"] == 0. and rule["parents"] == [pm.BASE, key, "idw"]
    values = {pm.BASE: base, key: base + .18, "idw": donor}
    materialize(values, recipes, recipes)
    np.testing.assert_allclose(values[frozen.candidate_id], base + .15)
    observations[~(train | val)] = 999.
    repeated, policies, _ = run(observations)
    assert repeated == frozen and policies == recipes
    observations[val] = base[val]
    rejected, _, _ = run(observations)
    assert rejected.candidate_id == pm.BASE


def test_discovery_cannot_replace_a_verified_consensus_by_an_empty_guard(monkeypatch):
    from ecodata.algorithms.dynamic_regime_selection import RegimeNode, resolve_scale_budget

    days = np.arange(120)
    bg = 10. + days % 3
    donor = bg + 1.
    key = "pm25.spatial_consensus"
    train, val = days < 60, (days >= 60) & (days < 90)
    tree = RegimeNode(node_id="root", candidate_id=key)
    state = dict(live="idw", series=donor, limit=.15, paired_training=True,
                 direction_fit=(bg[:40], donor[:40], donor[:40], days[:40] - 40))
    monkeypatch.setattr(pm, "limit_shift", lambda base, *args: base.copy())

    def run(truth):
        return pm.guard_quiet_periods(
            tree, pd.DataFrame({"background": bg}), {pm.BASE: bg, key: bg + .15}, truth,
            days, train, state, .20, .01, .5, resolve_scale_budget(len(days), days),
            val, np.zeros(len(days), dtype=bool))

    y = donor.copy()
    y[~(train | val)] = np.nan
    result, log = run(y)
    assert result is None and log["retained_verified_root"]
    assert tree.candidate_id == key
    y[val] = bg[val]
    result, log = run(y)
    assert result[0].candidate_id == pm.BASE
    assert not log["incumbent_review"]["validation"]["passed"]
