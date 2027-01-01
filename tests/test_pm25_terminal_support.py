"""A terminal repair sees counts only, never validation observations."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ecodata.algorithms.dynamic_regime_selection import RegimeNode, RegimeCondition, evaluate_condition
from ecodata.algorithms.pm25_local import balance_terminal_support


def sample(op="<"):
    tree = RegimeNode(node_id="root", condition=RegimeCondition(feature="pollutant_level", op=op, threshold=5.5),
                      left=RegimeNode(node_id="low"), right=RegimeNode(node_id="high"))
    days = np.arange(31)
    values = np.r_[np.arange(12), np.arange(5, 17), np.full(7, np.nan)]
    return (tree, pd.DataFrame({"pollutant_level": values}), days, days < 12,
            (days >= 12) & (days < 24), SimpleNamespace(min_leaf_samples=3, min_independent_units=3))


@pytest.mark.parametrize("op", ["<", ">", "<=", ">="])
def test_nearest_supported_cut_uses_no_confirmation_or_labels(op):
    tree, x, b, train, valid, budget = sample(op)
    result, audit = balance_terminal_support(tree, x, b, train, valid, budget)
    assert result.condition.threshold == 7.5
    assert tree.condition.threshold == 5.5
    assert sorted(audit[0]["validation"]) == [3, 9]
    assert sorted(audit[0]["previous_validation"]) == [1, 11]
    x.loc[~(train | valid), "pollutant_level"] = -100
    x["observed"] = 1.e9
    assert (result, audit) == balance_terminal_support(tree, x, b, train, valid, budget)
    assert balance_terminal_support(result, x, b, train, valid, budget) == (result, [])


def test_repeated_dates_and_no_feasible_cut_preserve_original():
    tree, x, b, train, valid, budget = sample()
    b[valid] = [12] * 4 + list(range(16, 24))
    assert balance_terminal_support(tree, x, b, train, valid, budget) == (tree, [])
    b[valid] = 1
    with pytest.raises(ValueError, match="separate"):
        balance_terminal_support(tree, x, b, train, valid, budget)


def test_ties_and_op_direction_keep_validation_counts_exact():
    for op in ("<", "<=", ">", ">="):
        tree, x, b, train, valid, budget = sample(op)
        x.loc[valid, "pollutant_level"] += .5
        out, evidence = balance_terminal_support(tree, x, b, train, valid, budget)
        lhs = evaluate_condition(x, out.condition)
        assert evidence[0]["validation"] == [int(sum(valid & side)) for side in (lhs, ~lhs)]
        assert min(evidence[0]["validation"]) >= 3
        assert out.condition.threshold == (8.5 if op in ("<", ">=") else 7.5)


def test_support_repair_matches_exhaustive_counts_on_repeated_dates():
    rng = np.random.default_rng(1229)
    for _ in range(60):
        tree, x, days, train, valid, budget = sample(rng.choice(["<", "<=", ">", ">="]))
        x.loc[valid, "pollutant_level"] = rng.integers(3, 15, valid.sum())
        days[valid] = rng.integers(12, 20, valid.sum())
        def valid_cut(cut, panel):
            left = evaluate_condition(x, tree.condition.model_copy(update={"threshold": cut}))
            return [np.unique(days[side & panel]).size >= 3 for side in (left, ~left)]
        expected = 5.5
        if sum(valid_cut(5.5, valid)) == 1:
            cuts = [c for c in np.arange(11) + .5 if all(valid_cut(c, train) + valid_cut(c, valid))]
            expected = min(cuts, key=lambda c: abs(c-5.5), default=5.5)
        result, _ = balance_terminal_support(tree, x, days, train, valid, budget)
        assert result.condition.threshold == expected


@pytest.mark.parametrize("op", ["<", "<=", ">", ">="])
def test_extreme_shift_cannot_swallow_a_small_development_region(op):
    # The former nearest cut would have been 113.5, turning 6/114 into
    # 114/6 and hiding the original small region inside 108 newcomers.
    tree = sample(op)[0]
    x = pd.DataFrame({"pollutant_level": np.r_[np.arange(120), 0, np.arange(109, 120)]})
    days = np.arange(len(x))
    budget = SimpleNamespace(min_leaf_samples=6, min_independent_units=2)
    result = balance_terminal_support(tree, x, days, days < 120, days >= 120, budget)
    assert result == (tree, [])


@pytest.mark.parametrize("old,start", [(1.5, 3), (5.5, 8)])
def test_receiver_cannot_more_than_double_and_donor_keeps_at_least_half(old, start):
    tree, x, days, train, valid, budget = sample()
    tree.condition.threshold = old
    budget.min_leaf_samples = budget.min_independent_units = 2
    # Both possible cuts have enough rows. The first would expand 2 to 5,
    # the second shrink 6 to 2.
    x.loc[valid, "pollutant_level"] = np.arange(start, start + 12)
    assert balance_terminal_support(tree, x, days, train, valid, budget) == (tree, [])


@pytest.mark.parametrize("dates", [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10],  # losing five independent dates down to two
    [0, 0, 0, 1, 1, 1, 2, 3, 4, 5, 6, 7],  # adding three independent dates to two
])
def test_date_retention_applies_even_when_row_counts_pass(dates):
    tree, x, days, train, valid, budget = sample()
    budget.min_independent_units = 2
    x.loc[valid, "pollutant_level"] = np.arange(6, 18)
    adjusted, log = balance_terminal_support(tree, x, days, train, valid, budget)
    assert adjusted.condition.threshold == 8.5 and log[0]["discovery"] == [9, 3]
    days[train] = dates
    assert balance_terminal_support(tree, x, days, train, valid, budget) == (tree, [])


@pytest.mark.parametrize("op,cut", [("<", .5), ("in", [0])])
def test_missing_parent_value_does_not_supply_child_support(op, cut):
    child = sample()[0]
    tree = RegimeNode(node_id="parent", condition=dict(feature="latitude", op=op, threshold=cut),
                      left=dict(node_id="end"), right=child)
    days = np.arange(36)
    x = pd.DataFrame({"latitude": np.r_[np.zeros(6), np.ones(12), np.zeros(12), np.ones(6)],
                      "pollutant_level": np.r_[np.zeros(6), np.arange(12), np.zeros(12), np.arange(5, 11)]})
    budget = SimpleNamespace(min_leaf_samples=3, min_independent_units=3)
    valid = days >= 18
    assert balance_terminal_support(tree, x, days, ~valid, valid, budget)[1][0]["validation"] == [3, 3]
    x.loc[30, "latitude"] = np.nan
    assert balance_terminal_support(tree, x, days, ~valid, valid, budget) == (tree, [])


def test_terminal_missing_measurements_and_sealed_rows_are_not_inspected_as_support():
    tree, x, days, train, valid, budget = sample()
    x["pollutant_level"] = x["pollutant_level"].astype(object)
    x.loc[~(train | valid), "pollutant_level"] = "not a number"
    x.loc[23, "pollutant_level"] = np.inf
    result, log = balance_terminal_support(tree, x, days, train, valid, budget)
    assert result.condition.threshold == 7.5
    assert log[0]["validation"] == [3, 8]
    assert log[0]["validation_blocks"] == [3, 8]
    assert balance_terminal_support(tree, x.drop(columns="pollutant_level"),
                                    days, train, valid, budget) == (tree, [])


def test_repeated_node_names_are_traced_by_path_and_distinct_dates():
    child, x, days, train, valid, budget = sample()
    tree = RegimeNode(node_id="parent", condition=dict(feature="latitude", op="<", threshold=.5),
                      left=child, right=child.model_copy(deep=True))
    frame = pd.concat([x.assign(latitude=0.), x.assign(latitude=1.)], ignore_index=True)
    days[1], days[20] = days[0], days[19]
    result, audit = balance_terminal_support(tree, frame, np.tile(days, 2),
                                            np.tile(train, 2), np.tile(valid, 2), budget)
    assert result.condition == tree.condition
    assert result.left.condition.threshold == result.right.condition.threshold == 7.5
    assert [entry["path"] for entry in audit] == ["rootL", "rootR"]
    for entry in audit:
        assert entry["previous_discovery"] == [6, 6]
        assert entry["previous_discovery_blocks"] == [5, 6]
        assert entry["discovery_blocks"] == [7, 4]
        assert entry["previous_validation_blocks"] == [1, 10]
        assert entry["validation_blocks"] == [3, 8]
