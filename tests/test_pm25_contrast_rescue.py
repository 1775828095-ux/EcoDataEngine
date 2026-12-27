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
