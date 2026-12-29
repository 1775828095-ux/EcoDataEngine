"""A paired PM2.5 rescue must use deployable inputs and original release gates."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ecodata.algorithms.group_optimization import materialize
from ecodata.algorithms.pm25_fallback import contrast_rescue, _quiet_cap
from ecodata.algorithms.pm25_local import BASE, PREFIX


def panel():
    days = np.arange(120)
    bg = 10. + days // 2 % 10
    features = pd.DataFrame({"background": bg})
    delta = np.where(days % 2 == 0, -.15, .15)
    # Neighbour helps on the lower side. The fitted offset is better on the other.
    truth = bg + np.sign(delta) * .8
    predictions = {BASE: bg, PREFIX+"idw": bg+delta, PREFIX+"station.bias.holdout": bg+.25}
    return dict(features=features, predictions=predictions, calibration=dict(live='idw', series=bg+delta, limit=.4), truth=truth, days=days,
                train=days<40, probes=np.zeros_like(days, bool), valid=(days>=40)&(days<70),
                diagnostic=(days>=70)&(days<100), audit=lambda x,m: {"status": "checked"},
                budget=SimpleNamespace(min_leaf_samples=6, min_independent_units=2, max_depth=1),
                margin=.01, wins=.5, peak=.2, boundary_limit=2., log={})


def test_alternate_tree_has_two_real_methods_and_no_sealed_input():
    data = panel()
    tree, frame, changes, recipes = contrast_rescue(**data)
    assert [c["selected"].removeprefix("pm25_rescue/") for c in changes] == [PREFIX+"idw", PREFIX+"station.bias.holdout"]
    assert len(recipes) == 2
    assert tree.condition.feature == "pm25_source_delta"
    assert "pm25_source_gap" in frame and "pm25_source_delta" not in data["features"]
    data["truth"][-20:] = np.nan
    data["calibration"]["series"][-20:] += 10.
    other, _, steps, _ = contrast_rescue(**data)
    assert other == tree and steps == changes


def test_single_veto_preserves_other_side_and_whole_audit_can_stop_it():
    data = panel()
    data["truth"][41:70:2] -= 2.
    tree, _, changes, _ = contrast_rescue(**data)
    assert tree.right.candidate_id == BASE
    assert [c["leaf"] for c in changes] == [0]
    assert data["log"]["vetoes"] == {"1":"validation"}
    data["audit"] = lambda x,m: {"status":"failed" if m.sum()==30 else "checked"}
    assert contrast_rescue(**data) is None
    assert data["log"]["result"] == "diagnostic_veto"


def test_insufficient_dates_and_overlap_fail_closed():
    data = panel()
    data["days"][70:100] = 70
    assert contrast_rescue(**data) is None
    data["probes"][41] = True
    with pytest.raises(ValueError, match="Overlapping"):
        contrast_rescue(**data)


def test_identical_method_never_counted_as_two_routes():
    data = panel()
    data["truth"][:] = data["predictions"][BASE] + .8
    assert contrast_rescue(**data) is None


def test_quiet_budget_cannot_grow_with_sealed_noise():
    data = panel()
    base = data["predictions"][BASE]
    truth, days, train = data["truth"], data["days"], data["train"]
    truth[~train] = np.nan
    assert _quiet_cap(base, truth, days, train, .20, .4) == pytest.approx(.16)
    assert _quiet_cap(base, truth, days, train, .20, .05) == pytest.approx(.05)
    assert _quiet_cap(base, truth, days, days<6, .20, .4) == 0


def test_bound_survives_frozen_replay():
    data = panel()
    tree, _, _, recipes = contrast_rescue(**data)
    full = data["predictions"].copy()
    materialize(full, recipes, recipes)
    for ix in np.array_split(data["days"], 7):
        bank = {k:v[ix] for k,v in data["predictions"].items()}
        materialize(bank, recipes, recipes)
        for key in (tree.left.candidate_id, tree.right.candidate_id):
            np.testing.assert_array_equal(full[key][ix], bank[key])
            assert np.all(np.abs(bank[key]-bank[BASE]) < .161)


def test_a_probe_cannot_rescue_a_capped_leaf_that_fails_discovery(monkeypatch):
    from ecodata.algorithms import pm25_fallback as fb
    data = panel()
    data["probes"][-20:] = True
    gain = fb.station_gain

    def fail_capped_side(values, baseline, truth, days, *args):
        if np.array_equal(days, np.arange(1, 40, 2)) and np.max(values - baseline) < .2:
            return False
        return gain(values, baseline, truth, days, *args)

    monkeypatch.setattr(fb, "station_gain", fail_capped_side)
    tree, _, _, _ = contrast_rescue(**data)
    assert tree.right.candidate_id == BASE
    assert data["log"]["vetoes"] == {"1": "discovery"}


def test_paired_rescue_uses_frozen_values_and_reserved_labels_cannot_change_rank():
    import json
    data = panel()
    x = data["predictions"][BASE]
    donor = data["calibration"]["series"]
    # The positive proposal also acts on dates when the donor and truth
    # both reverse. Direction support must veto just those moves.
    rows = data["days"] % 10 == 1
    donor[rows] = x[rows] - .3
    data["truth"][rows] = x[rows] - .8
    data["calibration"].update(paired_training=True, direction_fit=(
        x[:40], donor[:40], data["truth"][:40], data["days"][:40] - 40))
    tree, _, _, recipes = contrast_rescue(**data)
    assert data["log"]["bounded_ranking"] and data["log"]["direction_variants"]
    assert any("direction" in spec for spec in recipes.values())
    data["truth"][100:] = np.nan
    other, _, _, repeated = contrast_rescue(**data)
    assert other == tree and repeated == recipes
    frozen = json.loads(json.dumps(recipes))
    bank = dict(data["predictions"], idw=donor)
    full = dict(bank)
    materialize(full, frozen, frozen)
    for ix in np.array_split(data["days"], 9):
        part = {k: v[ix] for k, v in bank.items()}
        materialize(part, frozen, frozen)
        for key in frozen:
            np.testing.assert_array_equal(part[key], full[key][ix])
            assert np.max(abs(part[key] - part[BASE])) <= data["log"]["limit"] + 1.e-10


@pytest.mark.parametrize("interleaved", [False, True])
def test_partial_extension_only_fills_an_inactive_side_and_preserves_veto(interleaved):
    from ecodata.algorithms.dynamic_regime_selection import RegimeNode, RegimeCondition
    data = panel()
    x = data["predictions"][BASE]
    days = data["days"]
    low = days % 2 == 0 if interleaved else np.where(days < 40, days < 14, days % 2 == 0)
    data["features"]["pollutant_level"] = (~low).astype(float)
    donor = x + np.where(low, -.15, .15)
    data["truth"] = x + np.where(low, -.8, .8)
    data["predictions"][PREFIX + "idw"] = donor
    data["calibration"].update(series=donor, paired_training=True,
                               direction_fit=(x[:40], donor[:40], data["truth"][:40], days[:40] - 40))
    fixed = PREFIX + "station.bias.holdout"
    retained = RegimeNode(node_id="split", condition=RegimeCondition(
        feature="pollutant_level", op="<=", threshold=.5),
        left=RegimeNode(node_id="low", candidate_id=BASE),
        right=RegimeNode(node_id="high", candidate_id=fixed))
    updated, _, changes, recipes = contrast_rescue(**data, retained=retained)
    assert retained.left.candidate_id == BASE and retained.right == updated.right
    assert updated.left.candidate_id in recipes and [c["leaf"] for c in changes] == [0]
    assert data["log"]["inactive_periods"] == (0 if interleaved else 1)
    assert data["log"]["inactive_rows"] == int((low & data["train"]).sum())
    data["truth"][100:] = np.nan
    assert contrast_rescue(**data, retained=retained)[0] == updated
    vetoed = retained.model_copy(deep=True)
    vetoed.left.reason = "local_baseline_fallback"
    assert contrast_rescue(**data, retained=vetoed) is None
    assert data["log"]["protected_leaves"] == ["low"]
    assert not data["log"]["candidates"]
    data["truth"][low & data["valid"]] = x[low & data["valid"]]
    assert contrast_rescue(**data, retained=retained) is None
    assert data["log"]["candidates"][0]["veto"] == "validation"
    assert retained.left.candidate_id == BASE and retained.right.candidate_id == fixed


def test_single_veto_cannot_leave_a_numerically_uniform_policy():
    data = panel()
    # The left-side method already outputs the background on the right.
    # If the other side is vetoed, there is no need to route by group.
    x = data["predictions"][BASE]
    data["predictions"][PREFIX + "idw"][1::2] = x[1::2]
    data["truth"][41:70:2] -= 2.
    assert contrast_rescue(**data) is None
    assert data["log"]["result"] == "identical_after_limit"


def test_same_estimator_can_keep_a_real_direction_guard_on_only_one_side(monkeypatch):
    from ecodata.algorithms import pm25_fallback as fallback
    data = panel()
    days = data["days"]
    low = days % 4 < 2
    bg = np.where(low, 10., 20.)
    gap = np.where(days % 2, -.15, .15)
    data["features"] = pd.DataFrame({"background": bg})
    data["predictions"] = {BASE: bg, PREFIX+"idw": bg + gap}
    data["truth"] = bg + np.where(low, np.sign(gap), 1.)
    data["calibration"].update(
        series=bg+gap, paired_training=True,
        direction_fit=(bg[:60], (bg+gap)[:60], bg[:60]+1., days[:60]-60))
    monkeypatch.setattr(fallback, "discovery_cuts", lambda *a, **kw: [("background", 15., low)])
    tree, _, changes, recipes = contrast_rescue(**data)
    assert data["log"]["choice"] == "distinct_direction_policies"
    assert tree.left.candidate_id != tree.right.candidate_id
    assert len(recipes) == len(changes) == 2
    assert sum("direction" in spec for spec in recipes.values()) == 1
    replay = {**data["predictions"], "idw": bg + gap}
    materialize(replay, recipes, list(recipes))
    np.testing.assert_allclose(replay[tree.left.candidate_id], bg + gap)
    np.testing.assert_allclose(replay[tree.right.candidate_id], bg + np.maximum(gap, 0.))
    data["truth"][-20:] = np.nan
    second, _, _, after = contrast_rescue(**data)
    assert second == tree and after == recipes

@pytest.mark.parametrize("source", ["fit", "development", "validation"])
def test_same_date_in_different_rows_cannot_support_diagnostic_review(source):
    data = panel()
    days = data["days"]
    if source == "fit":
        bg = data["predictions"][BASE]
        data["calibration"]["direction_fit"] = (bg[:30], bg[:30], bg[:30], days[70:100])
    else:
        days[70:100] = days[:30] if source == "development" else days[40:70]
    with pytest.raises(ValueError, match="dates overlap"):
        contrast_rescue(**data)
