"""A PM10 diagnostic may trigger repair without deciding the final delivery."""
import numpy as np
import pandas as pd

from ecodata.algorithms import pm25_local as pm
from ecodata.desktop.recommendations import recommend_regime_plan


def _evaluate(truth):
    days = np.arange(len(truth))
    baseline = np.full(len(days), 10.)
    return recommend_regime_plan(
        pd.DataFrame({"pollutant_level": baseline}),
        {pm.BASE: baseline, pm.PREFIX + pm.RATIO: baseline + .1},
        truth, days, variable="PM10", task_id="paired_fusion",
        fixed_strata=days // 90, confirmation_mask=days >= 140,
        baseline_id=pm.BASE, review_unit="ug/m3", refine_groups=True,
        station_controls={pm.BASE: baseline, pm.RATIO: baseline + .6},
        station_repairs={pm.SPATIAL_CLIP: baseline + .04})


def test_no_safe_substitute_keeps_recovered_blend_for_independent_veto():
    truth = np.full(200, 11.)
    initial = _evaluate(truth)
    diagnostic = np.array(initial["freeze_review"]["diagnostic_dates"], dtype=int)
    assert diagnostic.size and diagnostic.max() < 140
    # Small errors against an exact background can fail the paired-tail
    # diagnostic without exceeding the local peak threshold.
    truth[diagnostic[::5]] = 10.
    reviewed = _evaluate(truth)
    screen = reviewed["freeze_review"]["repair_screen"]
    assert screen["primary_status"] == "failed" and not screen["severe"]
    assert not screen["activated"] and "station_repair" not in reviewed
    assert screen["retained_for_confirmation"] == "station_recovered_blend"
    assert reviewed["frozen_tree"] == initial["frozen_tree"]
    assert reviewed["verdict"] == "UNIFORM_VALIDATED"
    assert reviewed["batch_review"]["acceptance_rule"] == "paired_gain_tail_v1"

    truth[140:] = 10.
    rejected = _evaluate(truth)
    assert rejected["verdict"] == "GROUP_AUDIT_FAILED"
    assert rejected["three_way_confirmation"]["equal_sample_count"] == 60
    for key in ("confirmation_fingerprint", "frozen_tree", "freeze_review"):
        assert rejected[key] == reviewed[key]
    assert rejected["group_optimization"]["recipes"] == reviewed["group_optimization"]["recipes"]


def test_severe_diagnostic_still_vetoes_recovered_blend():
    truth = np.full(200, 11.)
    diagnostic = np.array(_evaluate(truth)["freeze_review"]["diagnostic_dates"], dtype=int)
    truth[diagnostic] = 9.99
    rejected = _evaluate(truth)
    screen = rejected["freeze_review"]["repair_screen"]
    assert screen["severe"] and screen["activated"]
    assert "retained_for_confirmation" not in screen
    assert rejected["frozen_tree"]["candidate_id"] == pm.BASE
    assert rejected["verdict"] == "PRUNED_TO_GLOBAL"


def test_recovered_candidate_veto_clears_pending_confirmation(monkeypatch):
    from ecodata.algorithms import dynamic_regime_selection as dr

    truth = np.full(200, 11.)
    diagnostic = np.array(_evaluate(truth)["freeze_review"]["diagnostic_dates"], dtype=int)
    truth[diagnostic[::5]] = 10.
    visited = []

    def screen(*args):
        key = args[-1]
        visited.append(key)
        return [dict(candidate=key, group="low")] if key == "station_recovered_blend" else []

    monkeypatch.setattr(dr, "_uniform_region_vetoes", screen)
    report = _evaluate(truth)
    review = report["freeze_review"]
    assert visited == [pm.PREFIX + pm.RATIO, "station_recovered_blend"]
    assert review["repair_screen"]["withdrawn_after_region_check"] == "station_recovered_blend"
    assert "retained_for_confirmation" not in review["repair_screen"]
    assert "verified_root" not in review and not review["regional_screen"]["passed"]
    assert report["frozen_tree"]["candidate_id"] == pm.BASE
    assert report["verdict"] == "PRUNED_TO_GLOBAL"
