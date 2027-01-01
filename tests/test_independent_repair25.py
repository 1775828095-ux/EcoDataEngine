"""A rejected joint repair must not veto unrelated, independently supported leaves."""
import numpy as np
import pandas as pd
import pytest

from ecodata.algorithms import dynamic_regime_selection as dr
from ecodata.algorithms.group_optimization import optimize


def _run(*, rain=False, ordinary=.5, other=.9, pooled_spike=False, sealed=0.):
    days = np.repeat(np.arange(60), 3)
    band = np.tile(np.arange(3), 60)
    if pooled_spike:
        # Only the noisy first region contributes on the peak date. Its
        # local error scale is larger than the scale across all three regions.
        rows = (days != 20) | (band == 0)
        days, band = days[rows], band[rows]
    train = days < 20
    check = (days >= 20) & (days < 40)
    source = np.ones(len(days))
    old = np.full(len(days), .1)
    old[check & (band == 0)] = ordinary
    old[check & (band == 1)] = .05
    old[(days == 20) & (band == 0)] = 1.8
    old[(days == 21) & (band == 1)] = 1.8
    replacement = np.choose(band, [.3, other, 3.])
    if pooled_spike:
        source[band == 0] = 10.
        source[days == 20] = 0.
        replacement[days == 20] = 1.8
        old[days == 20] = 6.
    # Deliberately share both display names and candidate IDs. Only the
    # traversal position identifies the leaf whose alternative should survive.
    def leaf():
        return dr.RegimeNode(node_id="duplicate", candidate_id="old")

    def split(cut, left, right):
        return dr.RegimeNode(node_id="split", candidate_id="old", left=left, right=right,
                             condition=dict(feature="pollutant_level", op="<", threshold=cut))

    tree = split(2, split(1, leaf(), leaf()), leaf())
    # Perfect only on validation. A veto cannot trigger another search.
    preds = dict(base=source, old=old, replacement=replacement, runner_up=np.where(check, 0., 2.))
    return optimize(tree, pd.DataFrame(dict(pollutant_level=band)), preds,
                    np.where(days >= 40, sealed, 0.), days, train, check, "base",
                    dr.resolve_scale_budget(len(days), days), .01, .5, peak_limit=.2,
                    rain_local_search={"absolute": .05} if rain else None,
                    protect_station_groups=not rain)


@pytest.mark.parametrize("rain", [False, True])
def test_mixed_repair_keeps_only_independent_winner(rain):
    # .9 beats the source but loses to the old route on most blocks.
    tree, report = _run(rain=rain)
    assert (tree, report) == _run(rain=rain, sealed=1e5)
    assert (tree.left.left.candidate_id, tree.left.right.candidate_id, tree.right.candidate_id) == (
        "replacement", "base", "old")
    first, second, healthy = report["groups"]
    assert first["reason"] == "verified_safe_substitute"
    assert first["independent_comparison"]["passed"]
    assert second["reason"] == "local_baseline_fallback"
    assert "replaces" not in healthy
    audit = report["repair_comparison"]
    assert audit["block_win_fraction"] < .5
    assert audit["decision"] == "local_veto"
    assert audit["independent_review"]["indices"] == [0]
    assert audit["independent_review"]["passed"]
    assert audit["rollback_review"]["safe"]
    withdrawn, = audit["attempted_groups"]
    assert not withdrawn["independent_comparison"]["passed"]


@pytest.mark.parametrize("rain", [False, True])
def test_unchanged_rejection_cannot_switch_to_an_easier_comparator(rain):
    # The second leaf already fell back in the first repair. Retaining the
    # first one would recreate the exact vector rejected by the pooled check.
    tree, report = _run(rain=rain, other=1.1)
    review = report["repair_comparison"]["independent_review"]
    assert review == dict(indices=[0], passed=False, reason="unchanged_rejection")
    assert tree.left.left.candidate_id == tree.left.right.candidate_id == "base"
    assert tree.right.candidate_id == "old"


def test_a_lower_mean_alone_cannot_save_a_substitute():
    tree, report = _run(ordinary=.1)
    audit = report["repair_comparison"]
    first = audit["attempted_groups"][0]["independent_comparison"]
    assert first["validation_rmse"] < first["comparator_rmse"]
    assert first["block_win_fraction"] < .5 and not first["passed"]
    assert tree.left.left.candidate_id == tree.left.right.candidate_id == "base"
    assert tree.right.candidate_id == "old"


def test_joint_guard_can_still_veto_locally_supported_substitute():
    tree, report = _run(pooled_spike=True)
    audit = report["repair_comparison"]
    assert audit["independent_review"]["indices"] == [0]
    assert not audit["independent_review"]["passed"]
    assert audit["independent_review"]["severe_blocks"] == 1
    assert audit["rollback_review"]["safe"]
    assert tree.left.left.candidate_id == tree.left.right.candidate_id == "base"
    assert tree.right.candidate_id == "old"
