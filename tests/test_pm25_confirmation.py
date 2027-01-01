"""An opening of the sealed dates may only veto a frozen station policy."""
import numpy as np
import pandas as pd
import pytest

from ecodata.algorithms import pm25_local as pm
from ecodata.desktop import paired_regimes
from ecodata.desktop.recommendations import recommend_regime_plan


def run_panel(y, *, diagnostic=()):
    base = np.full(200, 10.)
    t = np.arange(len(base))
    stress = np.isin(t, list(diagnostic))
    raw = {pm.BASE: base, "idw": np.where(stress, 5., base + 1.), pm.RATIO: base + .6}
    guarded = {pm.BASE: base, pm.PREFIX + "idw": base + .1, pm.PREFIX + pm.RATIO: base + .05}
    auxiliary = np.where(stress | ((t >= 140) & (t < 148)) | (t >= 170), 9.96, 10.04)
    return recommend_regime_plan(
        pd.DataFrame({"pollutant_level": base}), guarded, y, t,
        variable="PM25", task_id="paired_fusion", fixed_strata=t // 90,
        confirmation_mask=t >= 140, baseline_id=pm.BASE, review_unit="ug/m3",
        refine_groups=True, allow_verified_root=True, station_controls=raw,
        station_repairs={pm.PREFIX + "extra": auxiliary})


def test_either_half_of_confirmation_may_veto_but_never_reselect():
    t = np.arange(200)
    template = run_panel(np.full(200, 11.))
    assert template["verdict"] == "UNIFORM_VALIDATED"
    for final in (12., 9.):
        y = np.where(t < 140, 11., np.where(t < 148, 9., np.where(t < 170, 11., final)))
        r = run_panel(y)
        assert r["verdict"] != "UNIFORM_VALIDATED"
        for key in ("frozen_tree", "confirmation_fingerprint", "freeze_review", "fixed_stratum_mapping"):
            assert r[key] == template[key]
        assert r["group_optimization"]["recipes"] == template["group_optimization"]["recipes"]
        assert r["split_blocks"]["confirmation"] == 60
        assert r["three_way_confirmation"]["equal_sample_count"] == 60
        assert sum(r["split_blocks"].values()) == len(t)
        assert max(map(int, r["freeze_review"]["diagnostic_dates"])) < 140


def test_repair_uses_development_only_and_does_not_shrink_benchmarks():
    y = np.full(200, 11.)
    reference = run_panel(y)
    diagnostic = list(map(int, reference["freeze_review"]["diagnostic_dates"]))
    # The raw IDW comparator is perfect except on dates reserved by the challenger.
    # Ignoring those dates would incorrectly make IDW the best global control.
    assert run_panel(y, diagnostic=diagnostic)["global_best_candidate"] == pm.RATIO
    y[diagnostic] = 9.99
    repaired = run_panel(y, diagnostic=diagnostic)
    assert repaired["station_repair"]["diagnostic_dates"] == list(map(str, diagnostic))
    assert repaired["station_repair"]["original_fingerprint"] == reference["confirmation_fingerprint"]
    y[140:] = 9.
    other = run_panel(y, diagnostic=diagnostic)
    assert repaired["frozen_tree"] == other["frozen_tree"]
    assert other["three_way_confirmation"]["equal_sample_count"] == 60
    assert other["confirmation_fingerprint"] == reference["confirmation_fingerprint"]


def test_resume_cannot_borrow_reserved_status_from_request(tmp_path):
    station = {"paired_protocol": {}, "recommendation_isolation": {"status": "INSUFFICIENT"}}
    request = {"variable": "PM25", "recommendation_isolation": {"status": "RESERVED"}}
    with pytest.raises(ValueError, match="reserve"):
        paired_regimes.evaluate(None, station, request, tmp_path, api_key=None)


def test_incumbent_eligibility_is_decided_only_by_development():
    selection = dict(aggregate_gain=True, sufficient=True, stable_gain=True,
                     local_risk={"status": "NO_OBSERVED_DEGRADATION"})
    route = paired_regimes._pm_confirmation_route
    assert route(selection, require_stable_gain=True) == "incumbent"
    assert route(None, require_stable_gain=True) == "incumbent"
    for case in (dict(sufficient=False), dict(stable_gain=False), dict(aggregate_gain=False),
                 dict(local_risk={"status": "LIMIT_EXCEEDED"})):
        assert route(dict(selection, **case), require_stable_gain=True) == "group"
    assert route(dict(selection, stable_gain=False), require_stable_gain=False) == "incumbent"


def test_recovered_pm10_blend_can_be_repaired_before_confirmation(monkeypatch):
    t = np.arange(200)
    background = np.full(len(t), 10.)
    guarded = {pm.BASE: background, pm.PREFIX + pm.RATIO: background + .1}
    controls = {pm.BASE: background, pm.RATIO: background + .6}
    spatial = background + .04
    recovered = "station_recovered_blend"
    original = pm.repair_groups
    seen = []

    def observe(tree, features, predictions, recipes, truth, blocks, fit, probes, val, diagnostic,
                *args, **kwargs):
        assert tree.candidate_id == recovered and np.isnan(truth[t >= 140]).all()
        assert not any((fit | probes | val | diagnostic) & (t >= 140))
        seen.append(diagnostic.copy())
        return original(tree, features, predictions, recipes, truth, blocks, fit, probes,
                        val, diagnostic, *args, **kwargs)

    monkeypatch.setattr(pm, "repair_groups", observe)

    def run(truth):
        return recommend_regime_plan(
            pd.DataFrame({"pollutant_level": background}), guarded.copy(), truth, t,
            variable="PM10", task_id="paired_fusion", fixed_strata=t // 90,
            confirmation_mask=t >= 140, baseline_id=pm.BASE, review_unit="ug/m3",
            refine_groups=True, allow_verified_root=True, station_controls=controls,
            station_repairs={pm.SPATIAL_CLIP: spatial})

    truth = background + 1.
    clean = run(truth)
    assert seen and seen[0].any()
    assert clean["frozen_tree"]["candidate_id"] == recovered
    truth[seen[0]] = 9.99
    repair = run(truth)
    assert repair["station_repair"]["original_tree"]["candidate_id"] == recovered
    assert recovered in repair["group_optimization"]["recipes"]
    truth[t >= 140] = 10.
    veto = run(truth)
    assert all(np.array_equal(mask, seen[0]) for mask in seen)
    assert repair["confirmation_fingerprint"] == veto["confirmation_fingerprint"]
    assert repair["frozen_tree"] == veto["frozen_tree"]
    assert repair["group_optimization"]["recipes"] == veto["group_optimization"]["recipes"]
    assert veto["verdict"] not in ("UNIFORM_VALIDATED", "DYNAMIC_VALIDATED")


def test_spatial_recovery_keeps_both_parents_when_diagnostic_prefers_agreement():
    t = np.arange(200)
    base = np.full(len(t), 10.)
    # The neighbor and historical correction disagree on every tenth day.
    opposing = t % 10 == 0
    controls = {pm.BASE: base, "idw": np.where(opposing, base-.5, base+.5), pm.RATIO: base+.6}
    anchor = np.where(opposing, base-.05, base+.05)

    def run(y):
        guarded = {pm.BASE: base, pm.PREFIX+"idw": np.where(opposing, base-.1, base+.1),
                   pm.PREFIX+pm.RATIO: base+.15}
        return recommend_regime_plan(
            pd.DataFrame(dict(pollutant_level=base)), guarded, y, t, variable="PM10",
            task_id="paired_fusion", fixed_strata=t//90, confirmation_mask=t >= 140,
            baseline_id=pm.BASE, review_unit="ug/m3", refine_groups=True,
            station_controls=controls, station_repairs={pm.SPATIAL_CLIP: anchor})

    y = np.where(opposing, base, base+1.)
    accepted = run(y)
    assert accepted["verdict"] == "UNIFORM_VALIDATED"
    recipes = accepted["group_optimization"]["recipes"]
    assert recipes["station_recovered_blend"]["weight"] == .5
    assert recipes[accepted["frozen_tree"]["candidate_id"]]["operation"] == "pm25.agreement"
    rejected = run(np.where(t >= 140, base, y))
    assert rejected["verdict"] != "UNIFORM_VALIDATED"
    assert accepted["frozen_tree"] == rejected["frozen_tree"]
    assert accepted["confirmation_fingerprint"] == rejected["confirmation_fingerprint"]
    assert recipes == rejected["group_optimization"]["recipes"]
