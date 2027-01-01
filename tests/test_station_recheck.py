import numpy as np
import pandas as pd

from ecodata.algorithms import pm25_local as pm
from ecodata.algorithms.dynamic_regime_selection import RegimeCondition, RegimeNode, resolve_scale_budget


def test_large_beneficial_correction_and_hidden_local_harm():
    x = np.full(21, 10.)
    y = np.repeat([10.1, 15., 15.], 7)
    z = np.repeat([10.1, 12., 12.], 7)
    dates = np.arange(len(x))
    assert pm.review_correction(x, z, y, dates, .2)["passed"]
    z[0] = 9.8
    result = pm.review_correction(x, z, y, dates, .2)
    assert result["full"]["safe"] and result["unsafe_windows"] > 0
    assert not result["passed"]


def test_station_calibrations_replay_with_no_future_targets():
    x = np.arange(1., 41.)
    y = 1.2 * x + 1.
    state = pm.fit(x, y, np.arange(len(x)))
    state.update(parents=[], repair_sources=pm.fit_repair_sources(x, y, np.mean(y-x)))
    assert set(state["repair_sources"]) == {"station.bias.holdout", "source_affine"}
    values = {pm.BASE: x}
    pm.extend(state, values)
    np.testing.assert_allclose(values[pm.PREFIX+"source_affine"], pm.apply(state, x, y))
    assert "source_affine" not in pm.fit_repair_sources(np.ones(40), y, 1.)


def test_uniform_must_also_be_safe_in_small_region():
    blocks = np.arange(80)
    x = pd.DataFrame({"pollutant_level": blocks % 4})
    tree = RegimeNode(node_id="node",
                      condition=RegimeCondition(feature="pollutant_level", op="<", threshold=1.),
                      left=RegimeNode(node_id="a", candidate_id="prior"),
                      right=RegimeNode(node_id="b", candidate_id=pm.BASE))
    def check(candidate):
        return pm.uniform_review(tree, x, candidate, np.full(80, 10.), np.full(80, 11.),
                                 blocks, blocks < 40, blocks < 0, blocks >= 40,
                                 resolve_scale_budget(80, blocks), .01, .5, .2)
    assert all(v["passed"] for v in check(np.full(80, 11.)).values())
    assert not check(np.where(blocks % 4 == 0, 9.5, 11.))["validation"]["passed"]


def test_moderation_uses_diagnostic_days_only():
    from ecodata.algorithms.group_optimization import materialize
    dates = np.arange(28)
    frame = pd.DataFrame({"pollutant_level": dates % 2})
    tree = RegimeNode(node_id="root", candidate_id="candidate")
    def fit(future):
        truth = np.where(dates < 14, 11., future)
        preds = {pm.BASE: np.full(28, 10.), "candidate": np.full(28, 11.)}
        result, recipes, changes = pm.moderate_shift(
            tree, frame, preds, truth, dates, dates < 14, .2)
        key = result.candidate_id
        np.testing.assert_allclose(preds[key][dates >= 14], 10.2)
        materialize(preds, recipes, recipes)
        np.testing.assert_allclose(preds[key], 10.2)
        return recipes, changes
    assert fit(0.) == fit(999.)
    assert tree.candidate_id == "candidate"


def test_repair_pool_is_only_used_if_the_original_pool_fails():
    days = np.arange(80)
    x = pd.DataFrame({"pollutant_level": days % 2})
    key = pm.PREFIX + "initial"
    extra = pm.PREFIX + "source_affine"
    tree = RegimeNode(node_id="root", candidate_id=key)
    preds = {pm.BASE: np.full(80, 10.), key: np.full(80, 9.), extra: np.full(80, 11.)}
    result, log = pm.repair_groups(
        tree, x, preds, {}, np.full(80, 11.), days, days < 20, days < 0,
        (days >= 20) & (days < 40), (days >= 40) & (days < 60),
        [pm.BASE, key], resolve_scale_budget(80, days), .01, .5, .2,
        lambda *_: {"status": "checked"}, (extra,))
    assert result.candidate_id == extra
    assert log[0]["validation"]["validation_rmse"] == 0.
