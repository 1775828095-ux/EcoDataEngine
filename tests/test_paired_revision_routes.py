"""A paired recipe must not be routed by the old failure-count posterior."""
import json
from collections import Counter

import numpy as np
import pytest

from ecodata.desktop import paired_risk, recipe_trials as rt
from ecodata.desktop.sampling_risk import recipe_summary


def point(i, value=.5, base=2., *, weights=None):
    b = np.array([base])
    request = dict(reliable_selection=dict(weights=weights)) if weights else {}
    score, reason = rt.score(np.array([value]), b, np.zeros(1), "heldout", retained=b, request=request)
    return i, score, reason


def small_loss(i):
    return point(i) if i % 5 else point(i, 1.02, 1.)


def run(n, trial=small_loss, **kwargs):
    return rt.audit(n, "withheld_station", trial, paired=True, seed=13, **kwargs)["acceptance_sampling"]


def scope(n=40, mode="stratified"):
    return dict(mode=mode, population=n, previous=list(range(16)), development_new=list(range(16, 20)),
                seed=11, mask_phase=3, unit="withheld_station")


def test_both_strata_finish_despite_zero_posterior_and_development_never_releases():
    audit = run(40, scope=scope())
    assert audit["status"] == "checked" and audit["posterior_probability"] == 0
    assert audit["posterior_diagnostic_only"] and audit["acceptance_rule"] == paired_risk.RULE
    assert [r["inspected"] for r in audit["strata"]] == [20, 20]
    assert [r["failed"] for r in audit["strata"]] == [4, 4]
    assert len(set(audit["inspected_indices"])) == 40
    assert audit["panel_risks"]["已调组 overall"]["evidence_cap"] is None
    assert audit["panel_risks"]["未调组 overall"]["gain_supported"]
    assert set(audit["cohort_pooled_rmse"]) == {"已调组", "未调组"}
    assert run(40, scope=scope(mode="census"))["status"] == "checked"
    development = run(40, scope=scope(mode="development"))
    assert development["status"] == "pending" and development["development_only"]
    assert development["posterior_probability"] is None
    assert set(development["inspected_indices"]) == set(range(20))


@pytest.mark.parametrize("mode", ["stratified", "census"])
def test_exposed_gains_cannot_offset_unseen_degradation(mode):
    audit = run(40, lambda i: point(i) if i < 20 else point(i, 1.4, 1.), scope=scope(mode=mode))
    assert audit["status"] == "failed" and "未调组" in audit["reason"]
    assert not audit["risk"]["peak_ok"]
    assert run(20, scope=scope(n=20, mode=mode))["status"] == "pending"


def test_revision_draw_is_not_pre_screened_by_defect_posterior():
    # 980 exposed units, only 20 untouched. The old equal-quota posterior can
    # never reach .95 here. A stronger gain can still be independently supported.
    s = rt.revision_scope(dict(population=1000, inspected_indices=list(range(980)),
                               acceptance_rule=paired_risk.RULE, unit="withheld_station"))
    assert s["mode"] == "stratified"
    result = run(1000, lambda i: point(i), scope=s)
    assert [r["inspected"] for r in result["strata"]] == [20, 20]
    assert result["status"] == "checked" and result["posterior_probability"] < .95


def test_exclusion_uses_only_remaining_population_and_original_indices():
    result = run(25, excluded=[0, 1, 1, 2, 3, 4])
    assert result["census"] and result["status"] == "checked"
    assert result["available_population"] == result["inspected"] == 20
    assert set(result["inspected_indices"]) == set(range(5, 25))
    assert "剩余总体" in recipe_summary(result)
    assert rt.revision_scope(result) is None
    with pytest.raises(ValueError):
        run(20, excluded=[20])


def test_one_daily_denominator_and_separate_gap_and_fusion_checks():
    def test(i):
        _, gap, _ = point(i)
        _, blend, issue = small_loss(i)
        return i, [dict(gap, assessment="gap_fill"), dict(blend, assessment="fusion")], issue

    audit = run(20, test)
    assert audit["inspected"] == 20 and audit["failed"] == 4
    assert audit["status"] == "checked" and audit["posterior_probability"] == 0
    assert set(audit["panel_risks"]) == set(audit["pooled_rmse"]) == {"gap_fill", "fusion"}

    def partial(i):
        group, rows, reason = test(i)
        return group, rows[:1] if i == 0 else rows, reason
    incomplete = run(20, partial)
    assert incomplete["status"] == "pending" and incomplete["feedback"]["action"] == "check_reference"


def test_weighted_objective_keeps_weights_and_physical_rmse_guard():
    calls = Counter()
    weights = {"RMSE": 1., "MAE": 2.}

    def trial(i):
        calls[i] += 1
        return point(i, 1.02, 1., weights=weights) if i % 5 == 0 else point(i, weights=weights)

    result = run(20, trial)
    assert calls == Counter(range(20))
    assert result["status"] == "checked" and result["posterior_probability"] == 0
    assert result["risk"]["metric"] == "weighted_loss"
    assert "加权损失" in recipe_summary(result) and "RMSE" not in recipe_summary(result)
    assert result["pooled_rmse"]["overall"]["candidate"] == pytest.approx(.6388114, rel=1e-4)

    def unequal(i):
        base = np.array([1., 1., 1., 1.])
        candidate = np.array([0., 0., 0., 2.1])
        return i, *rt.score(candidate, base, base * 0, "heldout", retained=base,
                            request={"reliable_selection": {"weights": weights}})
    blocked = run(20, unequal)
    assert blocked["status"] == "failed" and blocked["pooled_error_increased"]


def test_perfect_baseline_and_unscored_results_fail_closed():
    severe = run(20, lambda i: point(i, 8., 0.))
    assert severe["status"] == "failed" and severe["risk"]["peak_unbounded"]
    json.dumps(severe, allow_nan=False)
    for issue, status in [("insufficient_score_support", "pending"),
                          ("recipe_output_missing_on_reference", "failed")]:
        report = run(40, lambda i: point(i) if i else (i, None, issue), scope=scope())
        assert report["status"] == status


def test_revision_loop_transmits_risk_and_checks_fresh_units(monkeypatch):
    # Exercise proposal, development and formal confirmation in the same order
    # as the desktop adapter. The model only sees aggregate screening evidence.
    import secrets
    monkeypatch.setattr(secrets, "randbits", lambda bits: 73)
    initial = dict(task="C1:fusion", id="old", steps=["original"])
    replacement = dict(id="new", steps=["replacement"])
    visits = []

    def evaluate(option, plan):
        trial = small_loss if option["id"] == "new" else lambda i: point(i, 4., 2.)
        data = rt.audit(400, "withheld_station", trial, paired=True, seed=13, scope=plan)
        visits.append((plan, data["acceptance_sampling"]))
        return data

    def send(payload):
        feedback = payload["bias_evidence"]
        assert feedback["posterior_diagnostic_only"]
        assert not feedback["risk"]["peak_ok"]
        assert payload["current_development"]["development_only"]
        assert "inspected_indices" not in json.dumps(payload)
        return dict(recipe="new")

    _, result, history, status = rt.tune_recipe(
        initial, evaluate(initial, None), [initial, replacement], evaluate, send, None, ())
    assert status == "passed" and result["status"] == "checked" and len(history) == 1
    assert [s and s["mode"] for s, _ in visits] == [None, "development", "development", "stratified"]
    exposed = set(visits[1][1]["inspected_indices"]) | set(visits[2][1]["inspected_indices"])
    checked = result["acceptance_sampling"]
    assert len(set(checked["inspected_indices"]) - exposed) == 63
    assert checked["posterior_probability"] < .95
    assert checked["panel_risks"]["未调组 overall"]["gain_supported"]
