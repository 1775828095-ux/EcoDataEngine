"""The desktop delivery API can replay a JSON policy on raw, unlabelled inputs."""
import json

import numpy as np
import pandas as pd
import pytest

from ecodata.algorithms import pm25_local as pm
from ecodata.desktop.paired_regimes import apply_delivery_policy


def cohort(*, prepared=False):
    clock = pd.date_range("2026-02-01", periods=2)
    values = {pm.BASE:np.array([10., 10.]), "idw":np.array([9., 11.]),
              pm.RATIO:np.array([12., 12.])}
    features = pd.DataFrame({"background":values[pm.BASE]})
    state = dict(method=pm.METHOD, calibration_version=2, scale=1., typical=1., upper=15.,
                 drift=0, live="idw", parents=[pm.RATIO, "idw"], historical_ratios=[pm.RATIO])
    tree = dict(node_id="split", condition=dict(feature="pm25_source_delta", op="<=", threshold=0.),
                left=dict(node_id="lower", candidate_id=pm.BASE),
                right=dict(node_id="upper", candidate_id=pm.PREFIX + pm.RATIO))
    report = json.loads(json.dumps(dict(pm25_state=state, frozen_tree=tree)))
    if prepared:
        pm.extend(state, values)
        pm.add_features(state, features, values)
    return report, features, values, clock


@pytest.mark.parametrize("prepared", [False, True])
def test_saved_station_tree_replays_without_observations_or_refitting(prepared, monkeypatch):
    report, features, values, clock = cohort(prepared=prepared)
    monkeypatch.setattr(pm, "fit", lambda *args, **kwargs: pytest.fail("Refit during deployment"))
    actual, ids = apply_delivery_policy(report, features, values, clock)
    np.testing.assert_allclose(actual, [10., 10.075], atol=1.e-12, rtol=0.)
    np.testing.assert_array_equal(ids, [pm.BASE, pm.PREFIX + pm.RATIO])


def test_contrast_alone_does_not_corroborate_an_unstable_ratio():
    report, features, values, clock = cohort()
    state = report["pm25_state"]
    state["contrast_source"] = state.pop("live")
    actual, ids = apply_delivery_policy(report, features, values, clock)
    np.testing.assert_array_equal(ids, [pm.BASE, pm.PREFIX + pm.RATIO])
    np.testing.assert_array_equal(actual, [10., 10.])


@pytest.mark.parametrize("error", ["partial", "forged_delta", "unguarded_ratio"])
def test_reject_inconsistent_precomputed_predictors(error):
    report, features, values, clock = cohort(prepared=True)
    if error == "partial":
        del values[pm.PREFIX + "idw"]
    elif error == "forged_delta":
        features["pm25_source_delta"] *= -1
    else:
        values[pm.PREFIX + pm.RATIO] = values[pm.RATIO].copy()
    with pytest.raises(ValueError):
        apply_delivery_policy(report, features, values, clock)


def nested(*, prepared):
    report, features, values, clock = cohort(prepared=prepared)
    inner, outer = "leaf_blend_2_1", "leaf_blend_10_2"
    report["group_optimization"] = {"recipes":{
        inner:dict(operation="spatial.blend", parents=[pm.PREFIX + pm.RATIO, pm.BASE], weight=.5),
        outer:dict(operation="spatial.blend", parents=[inner, pm.BASE], weight=.25),
    }}
    report["frozen_tree"]["right"]["candidate_id"] = outer
    loaded = json.loads(json.dumps(report, sort_keys=True))
    assert list(loaded["group_optimization"]["recipes"]) == [outer, inner]
    if prepared:
        values[inner] = .5 * values[pm.PREFIX + pm.RATIO] + .5 * values[pm.BASE]
        values[outer] = .25 * values[inner] + .75 * values[pm.BASE]
    return loaded, features, values, clock


@pytest.mark.parametrize("prepared", [False, True])
def test_unsorted_recipe_dependencies_are_reconstructed_from_raw_parents(prepared):
    args = nested(prepared=prepared)
    actual, ids = apply_delivery_policy(*args)
    np.testing.assert_array_equal(ids, [pm.BASE, "leaf_blend_10_2"])
    np.testing.assert_allclose(actual, [10., 10.009375], atol=1.e-12, rtol=0.)


@pytest.mark.parametrize("key", ["leaf_blend_2_1", "leaf_blend_10_2"])
def test_precomputed_blends_must_match_frozen_parents(key):
    report, features, values, clock = nested(prepared=True)
    values[key][1] += .01
    with pytest.raises(ValueError):
        apply_delivery_policy(report, features, values, clock)


def test_matching_clock_is_required_for_unlabelled_replay():
    report, features, values, clock = cohort()
    with pytest.raises(ValueError):
        apply_delivery_policy(report, features, values, clock[:-1])
