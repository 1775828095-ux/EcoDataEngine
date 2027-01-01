"""A PM2.5 leaf must not lose a supported method to an unsafe discovery fit."""

import numpy as np
import pandas as pd
import pytest

from ecodata.algorithms import dynamic_regime_selection as dr
from ecodata.algorithms import group_optimization as go
from ecodata.algorithms import pm25_local as pm


def _run(*, veto=False, episode=False, specialist=False):
    days = np.arange(120)
    train = days < 80
    low = days % 2 == 0
    bg = np.where(low, 11., 13.)
    panel = pd.DataFrame({"background": bg, "pollutant_level": bg})
    truth = bg - 2.
    preds = {
        pm.BASE: bg,
        "steady_low": truth + np.where(low, 1., 3.),
        "steady_high": truth + np.where(low, 3., 1.),
        "spiky": truth + np.where(low, np.where((days % 20 == 0) | ~train, 3., 0.), 4.),
    }
    if episode:
        # One low-side method only works in the first 20 discovery dates
        # of its own leaf. It beats the steady fit on pooled RMSE alone.
        preds["steady_low"][low] = truth[low] + 1.6
        preds["spiky"][low] = truth[low] + np.where(days[low] < 40, 0., 2.1)
    # The original low-side RMSE winner has four severe discovery dates.
    risk = go._local_risk(preds["spiky"][train & low], bg[train & low],
                          truth[train & low], days[train & low], .2)
    if episode:
        assert risk["safe"] and risk["rmse"] < 1.6
    else:
        assert risk["rmse"] < 1. and risk["severe_blocks"] == 4
    budget = dr.resolve_scale_budget(len(days), days)
    proposal = pm.propose_split(
        panel[train], {k: v[train] for k, v in preds.items()}, truth[train], days[train],
        budget, gates=(.01, .5, .2))
    if not episode:
        assert proposal["left"]["candidate_id"] == "steady_low"
    assert proposal["right"]["candidate_id"] == "steady_high"
    # A split from a different proposer can offer this same method only
    # to its eligible leaf, without promoting it into the global pool.
    offers = {"steady_low": preds.pop("steady_low")} if specialist else None
    tree = dr.fit_discovery_leaf_candidates(
        dr.RegimeNode(**proposal), panel, preds, truth, train, list(preds), baseline_id=pm.BASE)
    if veto:
        # Changing only validation labels may veto a leaf, never refit it.
        truth[low & ~train] = bg[low & ~train]
    return go.optimize(
        tree, panel, preds, truth, days, train, ~train, pm.BASE, budget, .01, .5,
        peak_limit=.2, protect_station_groups=True,
        station_specialists=offers,
        station_anchors={} if episode or specialist else {pm.SUPPORTED_IDW: bg - .5})


def test_safe_pair_survives_discovery_refit_and_station_optimization():
    tree, report = _run()
    assert (tree.left.candidate_id, tree.right.candidate_id) == ("steady_low", "steady_high")
    assert not report["repair_comparison"]["risk_groups"]


def test_validation_can_still_veto_only_the_unsafe_side():
    tree, _ = _run(veto=True)
    assert (tree.left.candidate_id, tree.right.candidate_id) == (pm.BASE, "steady_high")


def test_nonrepeatable_gain_rejected_even_when_there_are_no_optional_anchors():
    tree, report = _run(episode=True)
    assert (tree.left.candidate_id, tree.right.candidate_id) == ("steady_low", "steady_high")
    assert not report["repair_comparison"]["risk_groups"]


@pytest.mark.parametrize("episode", [False, True], ids=["peak", "single_period"])
def test_unstable_raw_fit_cannot_screen_out_an_eligible_specialist_before_ranking(episode):
    tree, report = _run(specialist=True, episode=episode)
    assert (tree.left.candidate_id, tree.right.candidate_id) == ("steady_low", "steady_high")
    low, high = report["groups"]
    assert low["specialist_trials"]["steady_low"]["reason"] == "eligible"
    assert "steady_low" not in high["trial_keys"]
