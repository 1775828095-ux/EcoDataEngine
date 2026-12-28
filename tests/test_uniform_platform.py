"""The automatic policy must decide on discovery, before proposing a partition."""
import numpy as np
import pandas as pd
import pytest

from ecodata.algorithms import dynamic_regime_selection as dr
from ecodata.algorithms.group_optimization import MAX_ROUNDS, optimize
from ecodata.algorithms.group_racing import WindowPrediction
from ecodata.algorithms.uniform_routing import PEAK_LIMIT, uniform_first
from ecodata.desktop import recommendations, service
from ecodata.desktop.group_graph_trials import check_window_candidates


@pytest.mark.parametrize("task", ["paired_fusion", "windowed_grid_fusion"])
@pytest.mark.parametrize("challenger,reason", [(0.5, "uniform_first"), (2., "no_uniform_gain")])
def test_no_local_risk_skips_online_partition_and_honest_tree(task, challenger, reason, monkeypatch):
    days = np.arange(240)
    seal = days >= 180
    frame = pd.DataFrame({"level": days % 3})
    offered = dict(node_id="hint", condition=dict(feature="level", op=">", threshold=.5),
                   left=dict(node_id="left", candidate_id="other"),
                   right=dict(node_id="right", candidate_id="base"))

    def forbidden(*args, **kwargs):
        pytest.fail("no partition request, fit, or second comparison tree is allowed")

    monkeypatch.setattr(service, "preview", forbidden)
    monkeypatch.setattr(dr, "propose_honest_sklearn_tree", forbidden)
    monkeypatch.setattr(dr, "refine_proposed_groups", forbidden)

    def run(outcome):
        return recommendations.recommend_regime_plan(
            frame, {"base": np.ones(240), "other": np.full(240, challenger)},
            np.where(seal, outcome, 0.), days, task_id=task, variable="temperature",
            initial_classification=offered, api_key="fixture", baseline_id="base",
            confirmation_mask=seal, fixed_strata=np.zeros(240), refine_groups=True, review_unit="K")

    result = run(0.)
    other = run(100.)
    assert result["uniform_routing"]["reason"] == reason
    assert not result["uniform_routing"]["launch_groups"]
    assert result["frozen_tree"]["condition"] is None
    assert result["frozen_tree"] == other["frozen_tree"]
    assert result["uniform_routing"] == other["uniform_routing"]


def test_risk_requires_independent_support_and_a_useful_complement():
    days = np.arange(120)
    budget = dr.resolve_scale_budget(len(days), days)
    x = pd.DataFrame({"zone": (days % 4 == 0).astype(int)})
    def route(mask):
        return uniform_first(x, {"source": np.ones(120), "candidate": np.where(mask, 1.6, .2)},
                             np.zeros(120), days, "source", budget, .01, .5, PEAK_LIMIT)
    assert route(x.zone == 1)["reason"] == "local_degradation"
    assert not route(days >= 0)["launch_groups"]
    # 120 observations at just two independent times are not 120 replicates.
    short = uniform_first(x, {"source": np.ones(120), "candidate": np.where(x.zone, 1.6, .2)},
                          np.zeros(120), days % 2, "source", budget, .01, .5, PEAK_LIMIT)
    assert not short["launch_groups"]


def test_local_search_reaches_complement_beyond_standalone_shortlist():
    days = np.arange(160)
    left = days % 2 == 0
    x = pd.DataFrame({"area": left.astype(int)})
    tree = dr.RegimeNode(node_id="root", candidate_id="uniform",
                         condition=dict(feature="area", op=">", threshold=.5),
                         left=dict(node_id="risk", candidate_id="uniform"),
                         right=dict(node_id="stable", candidate_id="uniform"))
    p = {"source": np.full(160, 13.), "uniform": np.full(160, 11.)}
    for i in range(MAX_ROUNDS + 1):
        p[f"same_side_{i}"] = np.full(160, 11.1 + i / 10.)
    p["complement"] = np.where(left, 8., 15.)
    result, trace = optimize(tree, x, p, np.full(160, 10.), days, days < 100, days >= 100,
                             "source", dr.resolve_scale_budget(len(days), days), .01, .5, peak_limit=PEAK_LIMIT)
    recipe = trace["recipes"][result.left.candidate_id]
    assert recipe["parents"] == ["uniform", "complement"]
    assert recipe["weight"] == pytest.approx(2/3)
    assert result.right.candidate_id == "uniform"
    assert len(trace["groups"][0]["rounds"]) <= MAX_ROUNDS


def test_incomplete_grid_does_not_hide_a_complete_discovery_option():
    frames = np.repeat(np.arange(4), 2)
    good = WindowPrediction(frames, lambda i: np.full(2, i, dtype=float))
    bad = WindowPrediction(frames, lambda i: np.full(2, np.nan))
    choices = {"source": np.ones(8), "valid": good, "bad": bad}
    assert check_window_candidates(choices, "source", np.arange(4)) == {"bad": "ValueError"}
    assert good.done == {0, 1}
    assert list(choices) == ["source", "valid"]
