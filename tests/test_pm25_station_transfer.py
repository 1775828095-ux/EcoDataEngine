"""PM2.5 time transfer, replay, source binding and independent vetoes."""
from types import SimpleNamespace
import json

import numpy as np
import pandas as pd
import pytest

from ecodata.algorithms import pm25_local as pm, pm25_station_transfer as model
from ecodata.algorithms.group_optimization import materialize
from ecodata.desktop.paired_regimes import _pm_replay_inputs


def sample():
    dates = np.arange(60)
    base = 20. + dates % 5
    live = base + np.where(dates % 2, 3., -3.)
    truth = .8*live + .2*base
    return base, live, truth, dates


def recipes():
    return model._recipes(dict(live="idw", direction_fit=sample()))


def test_preserves_support_bounds_and_exact_slices():
    b, live, _, _ = sample()
    live[0] = b[0]
    for key, recipe in recipes().items():
        raw = {pm.BASE: b, "idw": live}
        materialize(raw, json.loads(json.dumps({key: recipe})), [key])
        actual = raw[key]
        assert np.all((actual-b)*(actual-live) <= 0)
        assert actual[0] == b[0]
        assert np.count_nonzero(actual != b) > 45
        parts = [model.predict(b[i], live[i], recipe) for i in np.array_split(np.arange(60), 17)]
        np.testing.assert_array_equal(np.concatenate(parts), actual)


def test_opposed_folds_abstain_and_invalid_scale_is_rejected():
    b, live, _, _ = sample()
    recipe = recipes()["pm25_transfer/consensus/absolute/15"]
    recipe["models"][0][-1] *= -1.
    np.testing.assert_array_equal(model.predict(b, live, recipe), b)
    recipe["models"][0][2] = 0
    with pytest.raises(ValueError, match="Invalid PM2.5"):
        model.predict(b, live, recipe)


def test_short_or_duplicate_dates_cannot_fit():
    for b, live, truth, days in [sample(), tuple(x[:29] for x in sample())]:
        if len(days) >= 30:
            days[0] = days[1]
        assert not model._recipes(dict(live="idw", direction_fit=(b, live, truth, days)))


def test_replay_axes_and_parent_identity():
    b, live, truth, dates = sample()
    state = pm.fit(b, truth, dates, policy="stable")
    state.update(verified_idw_source="idw", parents=["idw"], live="idw", local_specialists=True,
                 repair_sources=pm.fit_repair_sources(b, truth, np.mean(truth - b)))
    k = "pm25_transfer/consensus/level/15"
    spec = recipes()[k]
    frame = pd.DataFrame({"background": b})
    profile = dict(result="frozen", models=spec["models"])
    report = dict(pm25_state=state, group_optimization=dict(recipes={k: spec}),
                  freeze_review=dict(transfer=profile))
    raw = {pm.BASE: b, "idw": live}
    axes, values = _pm_replay_inputs(report, frame, raw, dates)
    other = model.add_axes(frame, b, live, spec["models"])
    np.testing.assert_array_equal(values[k], model.predict(b, live, spec))
    for col in ["pm25_relative_gap", "pm25_donor_margin"]:
        np.testing.assert_array_equal(axes[col], other[col])
    assert list(frame.columns) == ["background"]
    with pytest.raises(ValueError, match="transfer feature"):
        _pm_replay_inputs(report, frame.assign(pm25_donor_margin=99.), raw, dates)
    # The deployment-only artifact omits the entire review trace.
    compact = dict(report, pm25_state=dict(state), frozen_tree={"condition":{"feature":"pm25_donor_margin"}})
    compact.pop("freeze_review")
    with pytest.raises(ValueError, match="routing parameters"):
        _pm_replay_inputs(compact, other, raw, dates)
    compact["pm25_state"]["transfer_routing"] = dict(profile, feature="pm25_donor_margin")
    routed, _ = _pm_replay_inputs(compact, frame, raw, dates)
    np.testing.assert_array_equal(routed.pm25_donor_margin, axes.pm25_donor_margin)
    spec["parents"].reverse()
    with pytest.raises(ValueError, match="transfer source"):
        _pm_replay_inputs(report, frame, raw, dates)


def _run(*, hidden=0., flip=False, overlap=False, veto=False):
    b, live, y, days = sample()
    fit = dict(live="idw", direction_fit=(b, live, y, days))
    times = days + (0 if overlap else 60)
    train, val, diag = days < 24, (days >= 24) & (days < 36), (days >= 36) & (days < 48)
    y = y.copy()
    y[days >= 48] = hidden
    if flip:
        y[val] = 2*b[val] - y[val]
    log = {}
    def audit(output, mask):
        np.testing.assert_array_equal(mask, diag)
        return {"status": "blocked" if veto else "checked"}
    result = model.propose(pd.DataFrame({"background": b}), {pm.BASE:b, "idw": live}, fit,
                           y, times, train, np.zeros_like(train), val, diag,
                           SimpleNamespace(min_leaf_samples=6, min_independent_units=2),
                           .01, .5, .2, audit, 2., None, log)
    return log, result


def test_never_refits_on_validation_or_confirmation():
    log, r = _run()
    other, shifted = _run(hidden=9.e6)
    assert log == other and log["result"] == "frozen"
    assert r[3] == shifted[3]
    assert r[0].condition is None
    assert _run(flip=True)[0]["result"] == "validation_gain"
    assert _run(veto=True)[0]["result"] == "diagnostic_audit"
    with pytest.raises(ValueError, match="overlap"):
        _run(overlap=True)


def test_joint_choice_cannot_beat_uniform_by_smoothing_the_baseline():
    b, live, truth, days = sample()
    # Two experts with different local errors, plus a perfect unmodified control.
    left = days % 2 == 0
    bank = {pm.BASE:b, "left": np.where(left, truth, 3*b-2*truth),
            "right": np.where(~left, truth, 3*b-2*truth)}
    axes = pd.DataFrame(dict(background=b, pm25_source_delta=live-b))
    budget = SimpleNamespace(min_leaf_samples=6, min_independent_units=2)
    def select(control):
        return model._select(axes, bank, {pm.BASE:b, "ref":control}, truth, days,
                             budget, .01, .5, .2, {})
    assert select(truth) is None
    name, _, a, c = select(live)
    assert name == "pm25_source_delta" and (a, c) == ("left", "right")


def test_split_parameters_reject_invalid_scale_or_lengths():
    b, live, _, _ = sample()
    models = recipes()["pm25_transfer/consensus/absolute/25"]["models"]
    frame = pd.DataFrame({"background": b})
    with pytest.raises(ValueError, match="routing parameters"):
        model.add_axes(frame, b, live, models[1:])
    models[0][2] = np.nan
    with pytest.raises(ValueError, match="routing parameters"):
        model.add_axes(frame, b, live, models)


def test_group_boundary_uses_original_geometry(monkeypatch):
    from ecodata.algorithms import dynamic_regime_selection as drs

    b, live, _, days = sample()
    # A known alternate split is used here only to exercise the boundary call.
    features = pd.DataFrame({"background": b})
    axes = model.add_axes(features, b, live, model._recipes(
        dict(live="idw", direction_fit=sample()))["pm25_transfer/consensus/level/15"]["models"])
    left = axes.pm25_relative_gap.to_numpy() <= 0
    target = np.where(left, live, b)
    monkeypatch.setattr(model, "_select", lambda *a: (
        "pm25_relative_gap", 0., "pm25_transfer/consensus/level/15", pm.BASE))
    calls = []
    def check(frame, *args, **kwargs):
        calls.append(list(frame.columns))
        return {"excessive": True}
    monkeypatch.setattr(drs, "audit_boundary_jumps", check)
    log = {}
    r = model.propose(features, {pm.BASE:b, "idw":live}, dict(live="idw", direction_fit=sample()),
                      target, days+60, days < 24, np.zeros(60, bool), (days>=24)&(days<36),
                      days>=36, SimpleNamespace(min_leaf_samples=6,min_independent_units=2),
                      .01, .5, .2, None, 2., None, log)
    assert r is None and log["result"] == "development_boundary"
    assert calls == [["background"]]


def test_spatial_curves_are_elementwise_and_do_not_need_reference_on_replay():
    from ecodata.algorithms import pm25_transfer_curve as curve
    x = np.arange(60)
    b = 6. + np.sin(x/3.)*2.
    l = b + np.cos(x/5.)
    y = b + (l-b)*.9
    models = dict(curve._models(b,l,y,"idw"))
    assert any("knots" in m for m in models.values())
    assert any("coef" in m for m in models.values())
    for key, rule in json.loads(json.dumps(models)).items():
        raw = {pm.BASE:b, "idw":l}
        materialize(raw, {key: rule}, [key])
        assert np.isfinite(raw[key]).all()
        assert np.all(np.abs(raw[key]-b) <= rule["cap"]+1e-12)
        if rule["spatial"]:
            assert np.all((raw[key]-b)*(raw[key]-l)<=1e-13)
        part = np.concatenate([model.predict(b[m], l[m], rule) for m in np.array_split(x, 17)])
        np.testing.assert_array_equal(raw[key], part)
    bad = next(v for v in models.values() if "knots" in v)
    with pytest.raises(ValueError, match="knots"):
        curve.predict(b, l, dict(bad,knots=[2.,2.,2.,2.,2.]))


def test_quantile_bands_cannot_borrow_confirmation_values():
    from ecodata.algorithms import pm25_transfer_curve as curve
    b,live,y,days = sample()
    frame = pd.DataFrame({"background": b, "pm25_source_delta":live-b})
    budget = SimpleNamespace(min_leaf_samples=6, min_independent_units=2)
    def run(hidden):
        evidence = {}
        out = curve.nominate(frame,dict(direction_fit=sample(),live="idw"),b,live,
                             np.where(days<40, y, hidden),days,days<40,budget,.01,.5,.2,evidence)
        return evidence, out
    l,r=run(1.e8),run(-1.e8)
    assert l[0]==r[0] and l[0]["curves"]["stable"]>0
    assert l[1][0]==r[1][0] and l[1][2]==r[1][2]


def test_historical_shift_abstains_if_the_neighbors_strongly_disagree():
    s = dict(kind="historical",bias=.2, gap_floor=1.)
    b = np.full(4, 8.)
    out = model.predict(b,np.array([6.,7.,8.,9.]),s)
    np.testing.assert_allclose(out,[8.,8.2,8.2,8.2])
    with pytest.raises(ValueError, match="local bias"):
        model.predict(b, b, dict(s,gap_floor=-1.))
