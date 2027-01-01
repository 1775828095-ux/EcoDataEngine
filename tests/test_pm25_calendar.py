"""Calendar experiments keep the source protocols and target days pinned."""
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def review(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    monkeypatch.syspath_prepend(str(ROOT / "tools" / "downstream"))
    import pm25_calendar_review
    return pm25_calendar_review


def test_time_windows_exclude_the_entire_prior_history(review):
    from pm25_calendar import bounds, period
    assert bounds(2024, 3) == (pd.Timestamp("2023-04-01"), pd.Timestamp("2024-03-31"))
    assert bounds(2024, 12) == (pd.Timestamp("2024-01-01"), pd.Timestamp("2024-12-31"))
    assert period("pm8/known", 2021, 2014) == "excluded"
    assert period("pm8/reserve", 2021, 2013) == "earlier"
    assert period("pm17", 2021, 2020) == "excluded"
    assert period("pm17", 2021, 2019) == "earlier"
    assert period("pm8/known", 2021, 2022) == "later"
    with pytest.raises(ValueError):
        bounds(2024, 7)


def test_check_both_controls_and_all_fingerprints(review):
    row = dict(key="key", stats=dict.fromkeys(review.CONTROLS, 1))
    row["stats"]["days"] = 60
    assert len(list(review.matched([row], [row]))) == 1
    with pytest.raises(ValueError, match="Unpaired"):
        list(review.matched([row, row], [row, dict(row, key="other")]))
    with pytest.raises(ValueError, match="Unpaired"):
        list(review.matched([row], [dict(row, stats=dict(row["stats"], idw_sse=1.1))]))


def test_leave_one_target_removes_all_repeated_years(review):
    data = pd.DataFrame({"window": ["calendar"] * 3, "aqs": ["a", "b", "a"],
                         "changed": [True] * 3, "complete_quarter": [True] * 3,
                         "delta_delivery_sse": [-4., 1., -2.]})
    for row in review.sensitivity(data):
        assert row["improved"] == row["worsened"] == 1
        assert row["min_without_one"] == -6.
        assert row["max_without_one"] == 1.


def test_disjoint_triples_prefers_forward_without_reusing_a_donor(review):
    sites = pd.DataFrame(dict(source="pm17", year=2020, site=[1]*3 + [2]*3 + [3]*3,
                             aqs=[1, 4, 5, 2, 4, 6, 3, 7, 8]))
    records = pd.DataFrame(dict(period=["earlier","later","later","later"], source="pm17",
                                year=[2018,2023,2021,2022], anchor=2020,
                                site=[1,1,2,3], aqs=["1","1","2","3"]))
    assert review.disjoint_triples(records, sites) == {(2021,"2"), (2022,"3")}


def test_capacity_floor_cannot_cross_observation(review):
    from pm25_guard_capacity import bound

    assert bound([-4, 1, 0, 2], 2) == pytest.approx(1.)
    assert bound([-4, 1, 0, 2], 4) == 0.
    assert bound([-4, 1, 0, 2], 0) == pytest.approx((21 / 4)**.5)


def test_capacity_rejects_unknown_errors_or_limit(review):
    from pm25_guard_capacity import bound

    for errors, limit in [([], 0), ([0], -1), ([float("nan")], 1), ([2], float("inf")), ([[2]], 1)]:
        with pytest.raises(ValueError):
            bound(errors, limit)

def test_candidate_delta_separates_cause_and_keeps_epsilon(review, tmp_path):
    from pm25_candidate_delta import differences

    data = pd.DataFrame({"year": 2024, "site": 1, "aqs": "012345678",
                         "day": pd.date_range("2024-01-01", periods=60),
                         "observed": 4., "background": 5., "idw": 4., "high": False,
                         "allowance": 1., "route": "test", "product": False,
                         "candidate": 5., "delivered": 5.})
    data.loc[1, ["observed", "high"]] = [5., True]
    for tag in ("a", "b"):
        folder = tmp_path / tag / "window"
        folder.mkdir(parents=True)
        if tag == "b":
            data.loc[:3, "candidate"] = [5.2, 4.9, 2.9, 5.0000001]
        data.to_csv(folder / "daily.csv", index=False)
    change, = differences(tmp_path / "a", tmp_path / "b", "test")
    assert change["product"] == "candidate" and change["changed"] == 4
    assert change["ordinary_added"] == 2 and change["high_exact_moved"] == 1
    assert change["ordinary_wrong_direction"] == change["ordinary_overshoot"] == 1
    data.loc[0, "idw"] = 4.1
    data.to_csv(folder / "daily.csv", index=False)
    with pytest.raises(AssertionError):
        list(differences(tmp_path / "a", tmp_path / "b", "unmatched"))
