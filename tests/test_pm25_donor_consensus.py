"""Independent uniform recovery must preserve stronger local policies and the sealed panel."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ecodata.algorithms import pm25_direction as direction, pm25_local as pm
from ecodata.algorithms.dynamic_regime_selection import RegimeNode
from ecodata.desktop.paired_regimes import apply_delivery_policy


def panels():
    days = np.arange(90)
    bg = 12. + days % 2
    fit = np.arange(-60, 0)
    x = 12. + fit % 2
    training = (x, x + .5, x + 1., fit)
    data = dict(features=pd.DataFrame({"pollutant_level": bg}), background=bg, incumbent=bg.copy(),
                truth=bg + 1., days=days, train=days < 36, probes=days < 0, valid=(days >= 36) & (days < 60),
                diagnostic=(days >= 60) & (days < 78), budget=SimpleNamespace(min_leaf_samples=6, min_independent_units=2),
                calibration=dict(direction_fit=training, live="idw", series=bg + .5, limit=.12, paired_training=True),
                margin=.01, wins=.5, peak=.2, audit=lambda v, m: {"status": "checked"}, partition=None, log={})
    return data


def test_consensus_uses_only_earlier_dates_and_cannot_displace_a_stronger_tree():
    data = panels()
    prediction, recipe = direction.uniform_challenge(**data)
    assert data["log"]["result"] == "frozen"
    data["truth"][78:] = 10000.
    later, other = direction.uniform_challenge(**data)
    assert other == recipe
    np.testing.assert_array_equal(later, prediction)
    data["incumbent"] += .4
    assert direction.uniform_challenge(**data) is None
    assert data["log"]["result"] == "development_veto"


def test_diagnostic_is_a_veto_and_uses_the_original_background(monkeypatch):
    data = panels()
    calls = []

    def shift(background, candidate, truth, blocks, peak):
        np.testing.assert_array_equal(background, data["background"][data["diagnostic"]])
        assert np.all(candidate > background)
        calls.append(len(blocks))
        return {"passed": True}

    monkeypatch.setattr(pm, "review_correction", shift)
    data["audit"] = lambda v, m: {"status": "failed"}
    assert direction.uniform_challenge(**data) is None
    assert calls == [18] and data["log"]["result"] == "diagnostic_risk"
    data["truth"][data["valid"]] = 0.
    assert direction.uniform_challenge(**data) is None
    assert data["log"]["result"] == "validation_veto" and calls == [18]


def test_ambiguous_days_and_inconsistent_folds_cannot_move():
    data = panels()
    _, recipe = direction.uniform_challenge(**data)
    bg = np.full(4, 12.)
    recipe["gap_floor"] = .25
    live = bg + [0., .25, .5, -.5]
    np.testing.assert_allclose(direction.donor_consensus(bg, live, recipe), bg + [0., 0., .12, 0.])
    recipe["model"]["folds"][0]["beta"] = [-1., 0., 0.]
    np.testing.assert_array_equal(direction.donor_consensus(bg, live, recipe), bg)
    recipe["model"]["folds"].pop()
    with pytest.raises(ValueError):
        direction.donor_consensus(bg, live, recipe)


def test_frozen_recipe_needs_the_original_verified_donor():
    data = panels()
    expected, recipe = direction.uniform_challenge(**data)
    key = direction.DONOR_CONSENSUS
    state = dict(parents=["idw", pm.RATIO], verified_idw_source="idw", method=pm.METHOD, scale=1., upper=18.)
    saved = dict(pm25_state=state, group_optimization=dict(recipes={key: recipe}),
                 frozen_tree=dict(node_id="root", candidate_id=key))
    bg = data["background"][:15]
    raw = {pm.BASE: bg, "idw": bg + .5, pm.RATIO: bg + 1.}
    args = pd.DataFrame({"background": bg}), raw, pd.date_range("2023-01-01", periods=len(bg))
    actual, _ = apply_delivery_policy(json.loads(json.dumps(saved)), *args)
    np.testing.assert_array_equal(actual, expected[:15])
    recipe["parents"][1] = pm.RATIO
    with pytest.raises(ValueError, match="donor recipe"):
        apply_delivery_policy(saved, *args)


@pytest.mark.parametrize("conflict", [True, False])
def test_only_corroborated_quiet_rule_can_survive_withdrawal(conflict):
    data = panels()
    bg = data["background"]
    station = data["calibration"]
    station["series"][-1] = bg[-1] - .5
    if conflict:
        station["series"][0] = bg[0] - .5
    source = pm.PREFIX + pm.RATIO
    bank = {pm.BASE: bg, source: bg + .5}
    tree = RegimeNode(node_id="root", candidate_id=source)
    result = pm.bounded_uniform_recovery(
        tree, data["features"], bank, data["truth"], data["days"], data["train"], data["valid"],
        data["probes"], data["diagnostic"], station, data["budget"], .2, .01, .5, data["audit"], data["log"])
    if conflict:
        assert not result and set(bank) == {pm.BASE, source}
        return
    (new, recipes, changes), _ = result
    assert changes[0]["selected"] == new.candidate_id
    actual = bank[new.candidate_id]
    assert actual[-1] == bg[-1] and np.all(actual[:-1] > bg[:-1])
    np.testing.assert_array_equal(actual, pm.limit_shift(bg, bank[source], recipes[new.candidate_id], station["series"]))
