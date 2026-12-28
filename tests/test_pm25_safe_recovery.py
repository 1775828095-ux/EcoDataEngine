"""The discovery search, support check and review must stay separate."""
from types import SimpleNamespace
import json

import numpy as np
import pandas as pd
import pytest

from ecodata.algorithms import pm25_direction, pm25_fallback as fb, pm25_local as pm
from ecodata.algorithms.group_optimization import materialize


def test_alternate_must_keep_weaker_half_gain_and_risk():
    days = np.arange(24)
    train = days < 20
    base = np.ones_like(days, float)
    truth = np.where(train, 0., np.nan)
    left = days % 2 == 0

    def row(score, err):
        return ((True, score), "background", 1., (left, ~left), ("a", "b"), (err, err), (), True)

    prev = row(4., np.r_[1.1, np.zeros(23)])

    def decide(gain, values):
        other = row(gain, values)
        return fb._choose_contrast(prev, other, base, truth, days, train, {})

    assert decide(3., base) is prev
    assert decide(5., np.r_[1.5, np.zeros(23)]) is prev
    assert decide(5., np.r_[1.01, 1.01, np.zeros(22)]) is prev
    assert decide(4., np.r_[np.zeros(20), np.full(4, 1000.)]) is not prev
    repeated = np.r_[days, np.zeros(20, int)]
    count, tail = fb._daily_harm(np.where(repeated == 0, 2., 1.), base[repeated],
                                 np.zeros(len(repeated)), repeated)
    assert count == 1 and tail == pytest.approx(1/3)


def training():
    days = np.arange(-60, 0)
    bg = np.where(days % 2 == 0, 10., 20.)
    return bg, bg + .5, bg + 1., days


def test_stability_is_fitted_on_unique_dates_and_a_single_conflict_stops_a_move():
    x, live, y, dates = training()
    assert pm25_direction.fit(x, live, y, dates % 10, retain_folds=True) is None
    plain = pm25_direction.fit(x, live, y, dates)
    model = pm25_direction.fit(x, live, y, dates, retain_folds=True)
    assert {k: v for k, v in model.items() if k != "folds"} == plain
    assert len(model["folds"]) == 3
    model["folds"][0]["beta"] = [-1., 0., 0.]
    result = pm25_direction.stable_move(model, x, live, x + .1, .2, .15)
    np.testing.assert_array_equal(result, x)
    model["folds"].pop()
    with pytest.raises(ValueError, match="folds"):
        pm25_direction.stable_move(model, x, live, x, .2, .15)


def test_training_challenger_only_after_no_standard_pair_and_replays_without_labels():
    days = np.arange(140)
    low = days % 2 == 0
    bg = np.where(low, 10., 20.)
    target = bg + np.where(low, 1., -1.)
    key = "pm25.spatial_consensus"
    live = bg + .5
    data = dict(features=pd.DataFrame({"background": bg}), predictions={pm.BASE: bg, key: bg},
                calibration=dict(live="idw", series=live, limit=.3, paired_training=True,
                                 direction_fit=training()),
                truth=target, days=days, train=days < 60, probes=days < 0,
                valid=(days >= 60) & (days < 90), diagnostic=(days >= 90) & (days < 120),
                audit=lambda x, m: {"status": "checked"},
                budget=SimpleNamespace(min_leaf_samples=6, min_independent_units=2, max_depth=1),
                margin=.01, wins=.5, peak=.2, boundary_limit=2., log={})
    result = fb.contrast_rescue(**data)
    assert result is not None, data["log"]
    tree, _, changes, recipes = result
    assert data["log"]["training_leaves"] == [0] and len(changes) == 1
    saved = json.loads(json.dumps(recipes))
    name = tree.left.candidate_id
    assert saved[name]["training_consensus"] and tree.right.candidate_id == pm.BASE
    for ix in np.array_split(days, 7):
        bank = {pm.BASE: bg[ix], key: bg[ix], "idw": live[ix]}
        materialize(bank, saved, [name])
        np.testing.assert_allclose(bank[name], bg[ix] + .15)
    target[120:] = np.nan
    assert fb.contrast_rescue(**data)[0] == tree
    target[60:90] = bg[60:90]
    assert fb.contrast_rescue(**data) is None
    assert data["log"]["vetoes"] == {"0": "validation"}
    for field in ("direction", "parents"):
        spec = dict(saved[name])
        spec.pop(field)
        with pytest.raises(ValueError):
            pm.limit_shift(bg, bg, spec, live)


def test_first_choices_do_not_trigger_the_training_variant():
    days = np.arange(120)
    low = days % 2 == 0
    bg = np.where(low, 10., 20.)
    truth = bg + np.where(low, 1., -1.)
    other = pm.PREFIX + "station.bias.holdout"
    log = {}
    result = fb.contrast_rescue(
        pd.DataFrame({"background": bg}),
        {pm.BASE: bg, "pm25.spatial_consensus": bg, pm.PREFIX + "idw": bg + .1, other: bg - .1},
        dict(live="idw", series=bg + .5, limit=.3, paired_training=True, direction_fit=training()),
        truth, days, days < 60, days < 0, (days >= 60) & (days < 90), days >= 90,
        SimpleNamespace(min_leaf_samples=6, min_independent_units=2, max_depth=1),
        .01, .5, .2, lambda x, m: {"status": "checked"}, 2., log)
    assert result is not None and log["training_option"]
    assert "training_attempts" not in log
    assert not log["training_leaves"]


def test_an_early_alternate_must_not_cancel_the_extended_feature_search(monkeypatch):
    # A has the best squared error on both initial sides. B protects
    # one side against occasional losses. Only the extra cut isolates
    # the exact region where A fails. Both proposals qualify on discovery.
    days = np.arange(300)
    coarse, rare = days % 2 == 0, days % 10 == 0
    bg = np.full(len(days), 10.)
    features = pd.DataFrame({"temporal_change": (~coarse).astype(float),
                             "change_per_hour": (~rare).astype(float)})
    a, b = pm.PREFIX + "idw", pm.PREFIX + "station.bias.holdout"
    values = {pm.BASE: bg, a: bg + np.where(rare, -.15, .15),
              b: bg + np.where(coarse, .05, -.05)}

    def cuts(features, train, *, exposed, extra):
        yield ("change_per_hour", .5, rare) if extra else ("temporal_change", .5, coarse)

    monkeypatch.setattr(fb, "discovery_cuts", cuts)
    monkeypatch.setattr(pm25_direction, "fit", lambda *a, **kw: None)
    log = {}
    result = fb.contrast_rescue(
        features, values, dict(live="idw", series=values[a], limit=.2, paired_training=True,
                               direction_fit=training()),
        bg + 1, days, days < 120, days < 0, (days >= 120) & (days < 210), days >= 210,
        SimpleNamespace(min_leaf_samples=6, min_independent_units=2, max_depth=1),
        .01, .5, .2, lambda x, m: {"status": "checked"}, 2., log)
    assert result and log["retry_cuts"] == 2 and log["qualified"] == 3
    assert result[0].condition.feature == "change_per_hour"
    assert log["proposed"] == [b, a]
