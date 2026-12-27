"""PM10 recovery is frozen before validation on independent dates."""
import numpy as np
import pytest

from ecodata.algorithms import pm25_local as pm
from ecodata.algorithms.dynamic_regime_selection import RegimeNode, resolve_scale_budget
from ecodata.desktop import paired_risk


def test_bounded_replay_and_unseen_labels():
    blocks = np.arange(90)
    bg = np.full(90, 10.)
    state = pm.fit(bg, np.where(blocks % 2, 11., 12.), blocks)
    state.update(parents=["idw"], spatial_source="idw", spatial_cap=.2, correction_cap=.1)
    pred = {pm.BASE: bg, "idw": bg + 9}
    pm.extend(state, pred)
    np.testing.assert_allclose(pred[pm.SPATIAL_CLIP], bg + .2)
    assert np.all(np.abs(pm.apply(state, bg, bg + 1.) - bg) <= .1 + 1.e-12)
    def choose(y):
        return pm.recover_station(
            RegimeNode(node_id="root", candidate_id=pm.BASE), None, pred, [pm.SPATIAL_CLIP],
            y, blocks, blocks < 30, blocks < 0, (blocks >= 30) & (blocks < 60),
            resolve_scale_budget(90, blocks), .2)
    first = choose(bg + 1.)
    assert first[0] == pm.SPATIAL_CLIP
    assert choose(np.where(blocks < 60, 11., -100.)) == first
    assert choose(bg)[0] is None


@pytest.mark.parametrize("discovery_gain,validation_gain", [(.001, .001), (.001, .10), (.10, .001)])
def test_recovery_requires_original_margin_in_each_period(discovery_gain, validation_gain):
    days = np.arange(90)
    bg = np.full(90, 10.)
    pred = {pm.BASE: bg, pm.SPATIAL_CLIP: bg + np.where(days < 30, discovery_gain, validation_gain)}
    chosen, checks = pm.recover_station(
        RegimeNode(node_id="root", candidate_id=pm.BASE), None, pred, [pm.SPATIAL_CLIP],
        bg + 1., days, days < 30, days < 0, (days >= 30) & (days < 60),
        resolve_scale_budget(90, days), .2)
    assert chosen is None
    audit = checks[pm.SPATIAL_CLIP]
    assert audit["development"]["passed"] == (discovery_gain > .01)
    assert ("validation" in audit) == (discovery_gain > .01)
    if "validation" in audit:
        assert not audit["validation"]["passed"]


def test_rejected_discovery_winner_cannot_reopen_competition_on_validation():
    days = np.arange(90)
    bg = np.full(90, 10.)
    winner = pm.PREFIX + "winner"
    pred = {pm.BASE: bg, pm.SPATIAL_CLIP: bg + .1, winner: bg + np.where(days < 30, .2, -.1)}
    chosen, checks = pm.recover_station(
        RegimeNode(node_id="root", candidate_id=pm.BASE), None, pred, [pm.SPATIAL_CLIP, winner],
        bg + 1., days, days < 30, days < 0, (days >= 30) & (days < 60),
        resolve_scale_budget(90, days), .2)
    assert chosen is None and not checks[winner]["validation"]["passed"]
    assert checks[pm.SPATIAL_CLIP]["development"]["passed"]
    assert "validation" not in checks[pm.SPATIAL_CLIP]


@pytest.mark.parametrize("last,census,diagnostic", [(1.05, True, True), (1.25, True, False),
                                                (1.05, False, False)])
def test_pooled_net_gain_is_diagnostic_only(last, census, diagnostic):
    rows = [dict(unit=str(i), count=1, baseline=dict(RMSE=1.), candidate=dict(RMSE=x),
                 baseline_loss=1., candidate_loss=x) for i, x in enumerate([.9]*19 + [last])]
    report = dict(census=census, population=20, failures=[], acceptance_rule=paired_risk.RULE,
                  risk=dict(peak_ok=True, gain_supported=False, tail_ok=False))
    result = paired_risk.station_net_review(
        dict(status="failed", sampled_scores=rows, acceptance_sampling=report), pooled=True)
    assert result["status"] == "failed"
    assert report["risk"].get("compensated_gain_diagnostic", False) == diagnostic
    assert not report["risk"]["tail_ok"]
