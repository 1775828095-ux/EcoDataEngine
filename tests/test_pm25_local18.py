"""Development-only retries for local PM2.5 risks."""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ecodata.algorithms.group_optimization import materialize
from ecodata.algorithms.pm25_fallback import contrast_rescue
from ecodata.algorithms.pm25_local import BASE, PREFIX, propose_split


BUDGET = SimpleNamespace(min_leaf_samples=6, min_independent_units=2, max_depth=1)
GATES = (.01, .5, .2)


def test_discovery_tertile_retry_requires_gates_and_recurrence():
    days = np.arange(120)
    level = days % 30
    low = level < 10
    obs = np.full(len(days), 15.)
    preds = {BASE: obs + 2., "low": obs + np.where(low, np.where(level < 8, 2., 0.), 9.),
             "other": obs + np.where(low, 2., .1)}
    args = ({"background": level}, preds, obs, days, BUDGET)
    assert propose_split(*args) is None
    log = {}
    split = propose_split(*args, gates=GATES, diagnostics=log)
    assert split["left"]["candidate_id"] == "low"
    assert split["right"]["candidate_id"] == "other"
    assert 9 <= split["condition"]["threshold"] < 10 and log["additional_cuts"] == 2
    preds["low"][60:] = obs[60:] + 9.
    assert propose_split(*args, gates=GATES) is None


def paired_panel(*, quiet):
    days = np.arange(120)
    low = days % 2 == 0
    if quiet:
        bg = 10. + days % 2
        # A quiet region with an occasional wrong-sign prediction. A
        # station-wide cap admits a severe local move on those dates.
        shift = np.where(days % 10 == 0, .2, np.where(days % 10 == 2, -.3, -.2))
        truth = bg + np.where(low, shift, .5)
        donor = bg + np.where(low, -.15, -.25)
        frame = pd.DataFrame({"background": bg})
        preds = {BASE: bg, PREFIX + "idw": donor}
    else:
        bg = np.full(len(days), 10.)
        sign = np.where(low, -1., 1.)
        truth = bg + .8 * sign
        donor = bg - .15
        frame = pd.DataFrame({"background": bg, "temporal_change": np.abs(sign),
                              "change_per_hour": sign})
        preds = {BASE: bg, PREFIX + "idw": donor, PREFIX + "station.bias.holdout": bg + .25}
    calibration = dict(live="idw", series=donor, limit=.4, paired_training=True,
                       direction_fit=(bg[:40], donor[:40], truth[:40].copy(), days[:40]-40))
    return dict(features=frame, predictions=preds, calibration=calibration,
                truth=truth, days=days, train=days < 40, probes=np.zeros_like(days, bool),
                valid=(days >= 40) & (days < 70), diagnostic=(days >= 70) & (days < 100),
                audit=lambda x, m: {"status": "checked"}, budget=BUDGET, margin=GATES[0],
                wins=GATES[1], peak=GATES[2], boundary_limit=2., log={})


def test_signed_change_can_separate_methods_without_using_reserved_truth():
    data = paired_panel(quiet=False)
    tree, _, changes, recipes = contrast_rescue(**data)
    assert tree.condition.feature == "change_per_hour"
    assert len(changes) == len(recipes) == 2
    data["truth"][100:] = np.nan
    data["features"].loc[100:, "change_per_hour"] = 5000.
    other, _, _, frozen = contrast_rescue(**data)
    assert other == tree and frozen == recipes
    data["truth"][40:70] = 10.
    assert contrast_rescue(**data) is None
    assert data["log"]["vetoes"] == {"0": "validation", "1": "validation"}


def test_only_rejected_side_retries_with_tighter_replayable_limit():
    data = paired_panel(quiet=True)
    tree, _, changes, recipes = contrast_rescue(**data)
    assert len(changes) == 1
    key = changes[0]["selected"]
    limit = recipes[key]["limit"]
    assert 0 < limit < data["log"]["limit"]
    bank = dict(data["predictions"], idw=data["calibration"]["series"])
    materialize(bank, recipes, recipes)
    assert np.max(np.abs(bank[key]-bank[BASE])) <= limit + 1.e-10
    data["truth"][70:100] = bank[BASE][70:100]
    assert contrast_rescue(**data) is None
    assert "diagnostic" in data["log"]["vetoes"].values()
