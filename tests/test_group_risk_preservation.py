"""Risk-aware replacement still needs independently supported block wins."""
import numpy as np
import pandas as pd
import pytest

from ecodata.algorithms import dynamic_regime_selection as dr
from ecodata.algorithms.group_optimization import optimize
from ecodata.desktop.paired_risk import PEAK_LIMIT


def run(*, alternative=True, only_validation=False, ordinary=None, sealed=0.):
    blocks = np.repeat(np.arange(60), 2)
    risk = np.tile([True, False], 60)
    # The risky graph wins on average, but creates a large spike on one
    # validation date. It also loses most dates to the safer alternative.
    usual = (.8 if alternative else 1.) if ordinary is None else ordinary
    spike = np.where(blocks % 20 == 0, 1.8, np.where(blocks % 20 < 9, 0., usual))
    if only_validation:
        spike[blocks < 20] = .2
    p = {"base": np.ones(len(risk)), "general": np.where(risk, 1.6, .1),
         "local": np.where(risk, spike, 3.)}
    if alternative:
        p["safe"] = np.where(risk, .765, 3.)
    tree = dr.RegimeNode(node_id="all", candidate_id="general",
                         condition=dict(feature="area", op=">", threshold=.5),
                         left=dict(node_id="at_risk", candidate_id="general"),
                         right=dict(node_id="stable", candidate_id="general"))
    features = pd.DataFrame(dict(area=risk.astype(int)))
    target = np.where(blocks < 40, 0., sealed)
    return optimize(tree, features, p, target, blocks, blocks < 20,
                    (blocks >= 20) & (blocks < 40), "base",
                    dr.resolve_scale_budget(len(blocks), blocks), .01, .5, peak_limit=PEAK_LIMIT)


@pytest.mark.parametrize("alternative, expected", [(True, "safe"), (False, "base")])
def test_verified_peak_protection_can_trade_mean_for_risk(alternative, expected):
    tree, report = run(alternative=alternative)
    check = report["repair_comparison"]
    assert check["validation_rmse"] > check["comparator_rmse"]
    assert check["validation_peak_groups"] == 1
    assert check["risk_groups"][0]["evidence"]["validation"]["severe_blocks"] == 1
    assert check["revised_risk"]["safe"]
    assert check["block_win_fraction"] >= .5
    assert check["decision"] == "safety_first" and report["local_repair"]
    assert tree.left.candidate_id == expected
    assert tree.right.candidate_id == "general"
    assert "replaces" not in report["groups"][1]
    assert (tree, report) == run(alternative=alternative, sealed=1e5)


def test_validation_only_failure_can_use_discovery_ranked_backup():
    tree, report = run(only_validation=True)
    assert report["repair_comparison"]["risk_groups"][0]["triggers"] == ["validation"]
    assert report["groups"][0]["screened_out"] == "local"
    assert tree.left.candidate_id == "safe"


def test_safety_override_does_not_bypass_repeatability():
    _, report = run(ordinary=0.)
    check = report["repair_comparison"]
    assert check["validation_peak_groups"] == 1
    assert check["block_win_fraction"] < .5
    assert not report["local_repair"]
    assert check["decision"] == "rejected"
    assert check["attempted_groups"][0]["replaces"] == "local"
