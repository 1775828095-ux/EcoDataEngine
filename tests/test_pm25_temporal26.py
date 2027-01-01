"""A good validation period cannot compensate for a reversed discovery half."""
import numpy as np
import pandas as pd
import pytest

from ecodata.algorithms import dynamic_regime_selection as dr
from ecodata.algorithms.group_optimization import optimize
from ecodata.algorithms.pm25_local import BASE


@pytest.mark.parametrize("case", ["direct", "blend", "repair"])
def test_station_rejects_transient_local_gain_and_keeps_stable_sibling(case):
    days = np.arange(120)
    low = days % 2 == 0
    discovery = days < 80
    later = discovery & (days >= 40)
    features = pd.DataFrame({"pollutant_level": np.where(low, 10., 18.)})
    background = features.pollutant_level.to_numpy()
    truth = background - 2.
    # The first half's improvement returns on validation. The second
    # discovery half loses locally, without breaching the 20% peak guard.
    # In the blend case the raw graph overshoots. The pooled fitted blend
    # nearly solves the first half but increases error in the second.
    early_error, late_error = (-4., 2.8) if case == "blend" else (.3, 2.1)
    transient = truth + np.where(low, np.where(later, late_error, early_error), 4.)
    preds = {BASE: background, "transient": transient, "stable": truth + np.where(low, 4., 1.)}
    initial = BASE if case == "blend" else "transient"
    if case == "repair":
        # Discovery prefers this graph. A single validation spike forces
        # repair, but must not make a one-period substitute eligible.
        previous = truth + np.where(low, np.where(discovery, .1, 1.5), 4.)
        previous[80] = truth[80] + 5.
        preds["old"] = previous
        initial = "old"
    tree = dr.RegimeNode(node_id="all", candidate_id=BASE,
                         condition=dict(feature="pollutant_level", op="<", threshold=14.),
                         left=dict(node_id="low", candidate_id=initial),
                         right=dict(node_id="high", candidate_id="stable"))
    chosen, report = optimize(
        tree, features, preds, truth, days, discovery, ~discovery, BASE,
        dr.resolve_scale_budget(len(days), days), .01, .5, peak_limit=.2,
        protect_station_groups=True, station_anchors={})
    assert report["global_candidate"] == BASE
    assert chosen.right.candidate_id == report["groups"][1]["selected"] == "stable"
    if case == "repair":
        assert report["repair_comparison"]["validation_peak_groups"] == 1
    assert chosen.left.candidate_id == report["groups"][0]["selected"] == BASE
    assert not report["recipes"]


def test_safe_offer_needs_two_source_wins_when_uniform_is_unsafe():
    # The uniform method wins early but creates large late spikes. A local
    # offer still has to beat both the original input and the uniform method.
    days = np.arange(120)
    fit = days < 80
    values = np.full(120, 10.)
    readings = pd.DataFrame({"pollutant_level": values})
    source = values + 2.
    uniform = values + np.where(days < 40, .4, 2.6)
    tree = dr.RegimeNode(node_id="region", candidate_id="uniform")

    def offer(request, features, rows, visible, originals, budget):
        assert np.array_equal(rows, fit)
        assert np.isnan(visible[~fit]).all()
        request["graph_trials"] = [{"status": "SCORED", "key": "registered"}]
        return {"registered": values + 1.}

    offer.local_only = True
    chosen, report = optimize(
        tree, readings, {BASE: source, "uniform": uniform}, values, days, fit, ~fit,
        BASE, dr.resolve_scale_budget(len(days), days), .01, .5, peak_limit=.2,
        protect_station_groups=True, station_anchors={}, graph_trials=offer)
    assert report["global_candidate"] == "uniform"
    group, = report["groups"]
    assert group["discovery_replacement"]["reason"] == "stable_against_source"
    assert chosen.candidate_id == "registered" and group["validation_rmse"] < group["comparator_rmse"]


def test_transient_unsafe_blend_is_only_a_rejected_reference_for_repair():
    days = np.arange(120)
    fit = days < 80
    truth = np.full(120, 10.)
    features = pd.DataFrame({"pollutant_level": truth})
    late = fit & (days >= 40)
    uniform = truth + np.where(late, .35, 1.8)
    alternate = truth + np.where(late, 1.6, -4.)
    uniform[0] = alternate[0] = 14.2
    tree = dr.RegimeNode(node_id="region", candidate_id="uniform")
    chosen, report = optimize(
        tree, features, {BASE: truth + 2., "uniform": uniform, "alternate": alternate},
        truth, days, fit, ~fit, BASE, dr.resolve_scale_budget(len(days), days), .01, .5,
        peak_limit=.2, protect_station_groups=True, station_anchors={})
    group, = report["groups"]
    assert group["replaces"].startswith("leaf_blend_")
    assert chosen.candidate_id == BASE and group["selected"] == BASE
    assert report["repair_comparison"]["risk_groups"][0]["triggers"] == ["development"]


def test_branch_diagnostic_keeps_only_its_own_verdict_and_reason():
    from ecodata.algorithms.pm25_local import repair_groups

    days = np.arange(120)
    fit, valid, check = days < 60, (days >= 60) & (days < 90), (days >= 90) & (days < 100)
    x = pd.DataFrame({"pollutant_level": days % 2})
    tree = dr.RegimeNode(node_id="root", candidate_id=BASE,
                         condition=dict(feature="pollutant_level", op="<", threshold=.5),
                         left=dict(node_id="low", candidate_id="low_offer"),
                         right=dict(node_id="high", candidate_id="high_offer"))
    values = np.full(len(days), 10.)
    predictions = {BASE: values + 2., "low_offer": values + .3, "high_offer": values - .1}

    def audit(prediction, scope):
        assert not (scope & ~check).any()
        if (prediction[scope] > 10.).all():
            return dict(status="failed", reason="tail_support", private_data=[1, 2])
        return dict(status="checked")

    result, (entry,) = repair_groups(
        tree, x, predictions, {}, values, days, fit, np.zeros_like(fit), valid,
        check, [BASE], dr.resolve_scale_budget(len(days), days), .01, .5, .2, audit)
    assert entry["branch_audit"] == {"status": "failed", "reason": "tail_support"}
    assert result.left.candidate_id == BASE and result.right.candidate_id == "high_offer"
