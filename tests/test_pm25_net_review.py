"""Paired PM2.5 station review and rollback are separate from trial-only outputs."""
import numpy as np
import pandas as pd

from ecodata.algorithms import pm25_local as pm
from ecodata.algorithms.dynamic_regime_selection import RegimeNode, resolve_scale_budget
from ecodata.desktop import paired_risk as risk


def review(candidate, *, census=True):
    background = [2., 1., 1., 1.]
    rows = [dict(unit=str(i), baseline=dict(RMSE=b), candidate=dict(RMSE=c), count=1)
            for i, (b, c) in enumerate(zip(background, candidate))]
    evidence = dict(peak_ok=True, gain_supported=True, tail_ok=False,
                    baseline_cvar=2., candidate_cvar=max(candidate))
    report = dict(population=len(rows), census=census, risk=evidence, failures=[],
                  acceptance_rule=risk.RULE, status="failed")
    return risk.station_net_review(dict(status="failed", acceptance_sampling=report,
                                        sampled_scores=rows))


def test_compensated_losses_remain_diagnostic_only():
    audit = review([1.9, .8, .8, 1.1])
    evidence = audit["acceptance_sampling"]["risk"]
    assert evidence["stable_mse_gain"] > 0 and evidence["compensated_gain_diagnostic"]
    assert audit["status"] == "failed" and not evidence["tail_ok"]
    for rejected in (review([1.9, .8, .8, 1.1], census=False), review([1., 1., 1., 1.1]),
                     review([1.9, .3, .3, 1.4]), review([2.1, .3, .3, 1.])):
        assert rejected["status"] == "failed"
        assert not rejected["acceptance_sampling"]["risk"].get("compensated_gain_diagnostic")


def test_failed_replacement_preserves_supported_low_concentration_region():
    blocks = np.arange(80)
    low = blocks % 2 == 0
    features = pd.DataFrame({"pollutant_level": np.where(low, 3., 18.)})
    scope = (blocks >= 40) & (blocks < 60)
    key = pm.PREFIX + "source"
    preds = {pm.BASE: np.full(80, 10.), key: np.where(low, 11., 8.)}
    tree = RegimeNode(node_id="root", candidate_id=key)
    result, entries = pm.repair_groups(
        tree, features, preds, {}, np.full(80, 11.), blocks, blocks < 20,
        blocks < 0, (blocks >= 20) & (blocks < 40), scope, list(preds),
        resolve_scale_budget(80, blocks), .01, .5, .2, lambda *_: {"status": "failed"})
    assert tree.condition is None
    assert result.left.candidate_id == key
    assert result.right.candidate_id == pm.BASE
    assert entries[0]["local_risk"]["severe_blocks"] == 10
    assert entries[0]["fallback_leaf"] == 1
