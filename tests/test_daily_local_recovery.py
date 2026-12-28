"""Regression tests for SWAT+ daily rainfall recovery on held station series."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ecodata.algorithms.dynamic_regime_selection import RegimeNode
from ecodata.algorithms.group_optimization import MAX_ROUNDS, materialize
from ecodata.algorithms.rain_delivery import assign_policy, freeze_policy


def _freeze(*, sealed=11., missing=False, dry=False, use_fixed=False, fail_validation=False):
    n = 180
    stage = np.arange(n)//60
    dates = pd.date_range("2016-01-01", periods=n).strftime("%Y-%m-%d").to_numpy()
    right = np.arange(n)%60 >= (56 if use_fixed else 30)
    if missing:
        right[stage == 2] = True
    frame = pd.DataFrame({"rain":right.astype(float)})
    background = np.where(right, 9., 4.)
    target = np.where(right, 9., 2.)
    donor = np.where(right, 9.05 if use_fixed else 1., 2. if use_fixed else .5)
    if dry:
        target[~right] = 0.
        background[~right] = 0.
    if fail_validation:
        target[stage == 1] = background[stage == 1]
    target[stage == 2] = sealed
    calendar = np.ones(n, int)
    if use_fixed:
        # One unsupported stratum stays at baseline so the calendar policy
        # genuinely reaches the regional screen before the guard is applied.
        calendar[np.arange(n)%60 == 59] = 2
    values = dict(base=background, donor=donor)
    recipes = {}
    initial = RegimeNode(node_id="r", condition=dict(feature="rain", op="<", threshold=.5),
                         left=RegimeNode(node_id="ordinary", candidate_id="base"),
                         right=RegimeNode(node_id="strong", candidate_id="base"))
    regions = [("ordinary", ~right & (stage < 2)), ("strong", right & (stage < 2))]
    report = freeze_policy(frame, values, target, dates, stage == 0, stage == 1, "base",
         SimpleNamespace(min_leaf_samples=6, min_independent_units=3),
         RegimeNode(node_id="root", candidate_id="base"), None, regions,
         list(values), calendar, dict(absolute=.05), .2, .01, .5, 2.,
         confirmation=stage == 2, partition=initial, recipes=recipes)
    return report, recipes, frame, values, calendar, right


def test_daily_local_blend_uses_development_only_and_replays_on_new_chunks():
    report, recipes, frame, values, calendar, right = _freeze()
    assert report["selected"]["kind"] == "dynamic"
    assert report == _freeze(sealed=-995.)[0]
    assert report["local_recovery"][0]["evaluated"] <= MAX_ROUNDS
    assert report["local_recovery"][1]["selected"] == "base"
    assert len(recipes) == 1
    replay = {key: values[key] for key in ("base", "donor")}
    materialize(replay, recipes, recipes)
    parts = []
    for index in np.array_split(np.arange(len(frame)), 7):
        out, keys = assign_policy(report["selected"], frame.iloc[index].reset_index(drop=True),
                                  {k:v[index] for k,v in replay.items()}, calendar[index])
        assert np.all(keys[right[index]] == "base")
        parts.append(out)
    np.testing.assert_allclose(np.concatenate(parts), np.where(right, 9., 2.))


@pytest.mark.parametrize("flag", ["missing", "dry", "fail_validation"])
def test_unsupported_or_failed_group_cannot_bypass_veto(flag):
    report, recipes, *_ = _freeze(**{flag:True})
    assert report["selected"] is None
    assert not recipes


def test_fixed_quarter_guard_excludes_only_the_vetoed_observable_region():
    report, _, frame, values, calendar, right = _freeze(use_fixed=True)
    assert report["candidates"][0]["reason"] == "regional_veto"
    assert report["selected"]["kind"] == "fixed"
    assert report["candidates"][1]["recovery"]["rolled_back"] == ["strong"]
    out, keys = assign_policy(report["selected"], frame, values, calendar)
    np.testing.assert_array_equal(out, np.where(right, 9., 2.))
    np.testing.assert_array_equal(keys, np.where(right, "base", "donor"))
