"""Regression checks ensuring strong verified algorithms survive group pruning/collapse."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms import dynamic_regime_selection as dr
from ecodata.algorithms.group_optimization import optimize
from ecodata.desktop import recommendations, windowed_grid_recipe as wr


def test_windowed_grid_delivers_verified_uniform_winner_when_groups_collapse(monkeypatch):
    from rasterio.crs import CRS
    from rasterio.transform import from_origin

    times = pd.date_range("2022-01-01", periods=10)
    source = SimpleNamespace(times=times, crs=CRS.from_epsg(4326))
    attrs = dict(
        quantity="temp",
        unit="K",
        mutation_reservation=dict(status="RESERVED"),
        mutation_confirmation_times=times[7:],
    )
    selected = [(i, i) for i in range(10)]
    sample = [(np.full((8, 8), float(i)), np.full((8, 8), float(i) + 1.0)) for i in range(10)]
    template = xr.Dataset(dict(temp=(("time", "y", "x"), np.zeros((10, 8, 8)))), coords=dict(time=times))
    transform = from_origin(0, 8, 1, 1)

    def deployment():
        for i in range(10):
            yield i, np.full((8, 8), float(i)), np.full((8, 8), float(i) + 1.0), transform

    def pruned_uniform_report(*args, **kwargs):
        return dict(
            verdict="UNIFORM_VALIDATED",
            frozen_tree=dict(node_id="root", condition=None, left=None, right=None, candidate_id="secondary_grid"),
            group_optimization=dict(recipes={}),
        )

    monkeypatch.setattr(recommendations, "recommend_regime_plan", pruned_uniform_report)
    report, out = wr.grouped_window_product(
        attrs, [], source, source, transform, selected, sample, template,
        wr.Resampling.bilinear, api_key=None, progress=None, deployment=deployment(),
    )
    assert report["verdict"] == "UNIFORM_VALIDATED"
    assert out is not None
    assert report["assignment_counts"]["secondary_grid"] == 10 * 8 * 8
    for i in range(10):
        np.testing.assert_equal(out.temp.values[i], float(i) + 1.0)


def test_recommend_regime_plan_promotes_verified_uniform_winner_and_blocks_tiny_gain():
    days = np.repeat(np.arange(16), 20)
    a = np.tile(np.arange(20, dtype=float), 16)
    x = dr.build_observable_pair_frame(a, a + 2.0)
    sealed = days >= 12
    # Candidate 'better' wins uniformly by +2.0 over 'base' across every block.
    preds = {"base": a, "better": a + 2.0}
    report = recommendations.recommend_regime_plan(
        x, preds, a + 2.0, days,
        confirmation_mask=sealed, fixed_strata=np.zeros(len(a)),
        baseline_id="base", task_id="windowed_grid_fusion",
        refine_groups=True, review_unit="K",
    )
    assert report["verdict"] == "UNIFORM_VALIDATED"
    assert report["frozen_uniform_candidate"] == "better"
    assert report["batch_review"]["status"] == "checked"

    # Tiny (<1%) improvement must still be rejected rather than promoted.
    preds_tiny = {"base": a, "tiny": a + 0.002}
    report_tiny = recommendations.recommend_regime_plan(
        x, preds_tiny, a + 0.5, days,
        confirmation_mask=sealed, fixed_strata=np.zeros(len(a)),
        baseline_id="base", task_id="windowed_grid_fusion",
        refine_groups=True, review_unit="K",
    )
    assert report_tiny["verdict"] == "PRUNED_TO_GLOBAL"


def test_prune_honest_tree_keeps_safe_substitute_when_non_rollback_children_collapse():
    blocks = np.arange(40)
    x = pd.DataFrame(dict(signal=np.where(blocks < 20, 0.0, 1.0)))
    # Two verified safe substitutes beat 'base' identically -> split gain is 0 (< 1%),
    # so collapse occurs without any child rolling back to 'base'.
    tree = dr.RegimeNode(
        node_id="root",
        candidate_id="unsafe_parent",
        condition=dr.RegimeCondition(feature="signal", op="<", threshold=0.5),
        left=dr.RegimeNode(node_id="L", candidate_id="safe_a", reason="verified_safe_substitute"),
        right=dr.RegimeNode(node_id="R", candidate_id="safe_b", reason="verified_safe_substitute"),
    )
    preds = {
        "base": np.full(40, 10.0),
        "unsafe_parent": np.full(40, 0.0),
        "safe_a": np.full(40, 1.0),
        "safe_b": np.full(40, 1.05),
    }
    res, log = dr.prune_honest_tree(
        tree, x, preds, np.zeros(40), blocks, blocks >= 0,
        budget=dr.resolve_scale_budget(40, blocks), rollback_base="base",
        min_relative_gain=0.95,
    )
    assert any(item["reason"] == "unrepeatable_honest_gain" for item in log)
    assert res.condition is None
    assert res.candidate_id == "safe_a"
    assert res.reason == "verified_safe_substitute"


@pytest.mark.parametrize("level", [12.0, 10.75])
def test_station_guard_preserves_safe_sibling_when_diluted_by_local_veto(level):
    # 12 blocks (6 train, 6 val) x 40 rows each = 480 rows.
    # Left slice (first 2 rows per block = 5% of data) improves cleanly;
    # Right slice (remaining 95% of data) has a validation peak violation and must roll back to base.
    # Overall RMSE drops cleanly (zero severe blocks), at level=10.75 the pooled gain is below 1%.
    days = np.repeat(np.arange(12), 40)
    pos = np.tile(np.arange(40), 12)
    train = days < 6
    x = pd.DataFrame(dict(pollutant_level=np.where(pos < 2, 1.0, 20.0)))
    base = np.full(len(days), 10.5)
    truth = np.where(pos < 2, level, 10.0)
    # 'good_left' solves pos<2 (err 0 vs 1.5 or 0.25) cleanly, but is inaccurate on pos>=2 (err 3.0).
    # 'risky_right' beats base cleanly on 5/6 val blocks (err 0.1 vs 0.5) so un-vetoed average beats rollback,
    # while day 6 spikes (err 3.5 -> peak >20%) forcing local veto on right slice only.
    algo_left = np.where(pos < 2, level, 13.0)
    risky_right = np.where((pos >= 2) & ((days < 6) | (days != 6)), 10.1, np.where(pos >= 2, 13.5, 10.5))
    preds = {"base": base, "good_left": algo_left, "risky_right": risky_right}
    tree = dr.RegimeNode(
        node_id="root",
        condition=dr.RegimeCondition(feature="pollutant_level", op="<", threshold=10.0),
        left=dr.RegimeNode(node_id="safe_low", candidate_id="good_left"),
        right=dr.RegimeNode(node_id="risky_high", candidate_id="risky_right"),
    )
    budget = dr.resolve_scale_budget(len(days), days, scale_tier="small")
    chosen, report = optimize(
        tree, x, preds, truth, days, train, ~train, "base", budget,
        0.02, 0.5, peak_limit=0.20, protect_station_groups=True,
    )
    assert chosen.condition is not None
    assert chosen.left.candidate_id == "good_left"
    assert chosen.right.candidate_id == "base"
    assert report["repair_comparison"]["decision"] == "local_veto"
    if level == 10.75:
        review = report["repair_comparison"]["rollback_review"]
        assert 0.99 < review["validation_rmse"] / review["comparator_rmse"] < 1
        assert review["active_gain"]["passed"]
        assert review["active_gain"]["rows"] == 12


def test_verified_background_win_blocks_reintroduction_of_uniform_parent():
    # The global adjustment improves the many high records, but on the
    # sparse low group both development and validation prefer the original.
    days = np.repeat(np.arange(16), 40)
    low = np.tile(np.arange(40), 16) < 2
    x = pd.DataFrame(dict(pollutant_level=np.where(low, 1., 10.)))
    truth = np.full(len(x), 10.)
    preds = {"base": np.where(low, 10., 12.),
             "shared": np.where(low, 10.3, 11.)}
    tree = dr.RegimeNode(node_id="root", candidate_id="shared",
                         condition=dr.RegimeCondition(feature="pollutant_level", op="<", threshold=5.),
                         left=dr.RegimeNode(node_id="low", candidate_id="shared"),
                         right=dr.RegimeNode(node_id="high", candidate_id="shared"))
    train = days < 8
    budget = dr.resolve_scale_budget(len(x), days, scale_tier="small")
    chosen, detail = optimize(tree, x, preds, truth, days, train, ~train, "base", budget,
                              .01, .5, peak_limit=.20, protect_station_groups=True)
    left = detail["groups"][0]
    assert left["verified_background_win"]["block_win_fraction"] == 1.
    assert left["reason"] == "local_gain_verified" and left["verified_choice"] == "background"
    result, _ = dr.prune_honest_tree(chosen, x, preds, truth, days, ~train, budget=budget,
                                     rollback_base="base", protect_station_groups=True,
                                     discovery_mask=train, prune_on_boundary_jump=False)
    assert result.condition is not None
    assert result.left.candidate_id == "base" and result.right.candidate_id == "shared"


@pytest.mark.parametrize("left_error,keep", [(0.75, True), (0.995, False)])
def test_small_regional_change_compared_on_changed_routes(left_error, keep):
    # A uniform non-background parent remains useful on the other 95%.
    # A good local gain survives; a sub-1% local gain still cannot qualify.
    days = np.repeat(np.arange(16), 40)
    low = np.tile(np.arange(40), 16) < 2
    x = pd.DataFrame(dict(pollutant_level=np.where(low, 1., 10.)))
    truth = np.full(len(x), 10.)
    shared = np.where(low, 11., 12.)
    preds = {"base": truth + 3., "shared": shared, "local": truth + left_error}
    tree = dr.RegimeNode(node_id="root", candidate_id="shared",
                         condition=dr.RegimeCondition(feature="pollutant_level", op="<", threshold=5.),
                         left=dr.RegimeNode(node_id="low", candidate_id="local"),
                         right=dr.RegimeNode(node_id="high", candidate_id="shared"))
    budget = dr.resolve_scale_budget(len(x), days, scale_tier="small")
    out, _ = dr.prune_honest_tree(tree, x, preds, truth, days, days >= 8, budget=budget,
                                  rollback_base="base", protect_station_groups=True,
                                  discovery_mask=days < 8, prune_on_boundary_jump=False)
    assert (out.condition is not None) is keep
    if keep:
        assert out.left.candidate_id == "local" and out.right.candidate_id == "shared"
    else:
        assert out.candidate_id == "shared"
