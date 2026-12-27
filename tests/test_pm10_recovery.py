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


@pytest.mark.parametrize("last,census,passed", [(1.05, True, True), (1.25, True, False),
                                                (1.05, False, False)])
def test_full_review_keeps_peak_veto(last, census, passed):
    rows = [dict(unit=str(i), count=1, baseline=dict(RMSE=1.), candidate=dict(RMSE=x),
                 baseline_loss=1., candidate_loss=x) for i, x in enumerate([.9]*19 + [last])]
    report = dict(census=census, population=20, failures=[], acceptance_rule=paired_risk.RULE,
                  risk=dict(peak_ok=True, gain_supported=False, tail_ok=False))
    result = paired_risk.station_net_review(
        dict(status="failed", sampled_scores=rows, acceptance_sampling=report), pooled=True)
    assert (result["status"] == "checked") == passed
