"""Gated PM2.5 splits may retry a rejected pair without changing the criteria."""
from types import SimpleNamespace

import numpy as np

from ecodata.algorithms import pm25_local as pm


def choose(*, competitor=1.1, gates=(.01, .5, .2), alternative=1.):
    days = np.arange(80)
    low = days % 2 == 0
    obs = np.full(days.size, 10.)
    panel = {"background": np.where(low, 0., 1.)}
    preds = {
        pm.BASE: obs + 4.,
        "volatile": obs + np.where(low, np.where(days < 40, 0., 1.15), 4.),
        "high": obs + np.where(low, competitor, .1),
        "steady": obs + np.where(low, alternative, 3.),
        "other": obs + np.where(low, alternative + .025, 2.),
    }
    budget = SimpleNamespace(min_leaf_samples=6, min_independent_units=2, max_depth=2)
    log = {}
    tree = pm.propose_split(panel, preds, obs, days, budget, gates=gates, diagnostics=log)
    return tree, log


def test_rejected_discovery_pair_can_use_a_repeatable_runner_up():
    # The best pooled left fit loses to "high" in period two. Two alternative
    # pairs qualify, so the stronger worst-period gain must win.
    tree, log = choose()
    assert tree["left"]["candidate_id"] == "steady"
    assert tree["right"]["candidate_id"] == "high"
    assert log["cuts"] == log["repeatable"] == log["supported"] == 2


def test_no_retry_without_gates_or_after_a_valid_primary_pair():
    assert choose(gates=None)[0] is None
    tree, _ = choose(competitor=1.5)
    assert tree["left"]["candidate_id"] == "volatile"
    assert tree["right"]["candidate_id"] == "high"


def test_alternatives_cannot_bypass_the_existing_margin():
    tree, log = choose(alternative=1.095)
    assert tree is None
    assert log["repeatable"] == log["cuts"] == 2
    assert log["supported"] == 0
