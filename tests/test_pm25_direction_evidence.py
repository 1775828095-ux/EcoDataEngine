"""Validate the published comparison of daily PM2.5 errors."""

import csv
import math
from pathlib import Path

import pytest

from tools.downstream.pm25_temporal_audit import PANELS, EXPECTED

BASE = Path(__file__).resolve().parents[1] / "docs/validation/downstream/followup"


@pytest.fixture(params=["pm_direction", "pm_bands"])
def rows(request):
    def read(name):
        with (BASE / request.param / name).open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))
    return read


def test_changes_reconcile_by_station_and_window(rows):
    pairs = rows("day_changes.csv")
    stations = rows("stations.csv")
    by_id = {(row["scope"], row["aqs"], row["version"]): row for row in stations}
    assert len(by_id) == len(stations) == 2 * sum(EXPECTED.values())
    assert len({(r["panel"], r["aqs"]) for r in pairs}) == len(pairs) == sum(EXPECTED.values())
    for row in pairs:
        assert int(row["added"]) == sum(int(row[k]) for k in ("opposite", "overshot", "exact_background"))
        for version, delta in [("old", "removed"), ("new", "added")]:
            s = by_id[row["panel"], row["aqs"], version]
            assert int(row["common"]) + int(row[delta]) == (
                int(s["delivery_ordinary_worse"]) + int(s["delivery_high_worse"]))
    for r in rows("routes.csv"):
        old, new = (by_id[r["panel"], r["aqs"], v] for v in ("old", "new"))
        assert old["background_rmse"] == new["background_rmse"]
        assert old["idw_rmse"] == new["idw_rmse"]
        assert (r["product"] == "True") == bool(int(new["products"]))
        if r["panel"] == "pm25main":
            assert r["sealed_check"] == "OK"


def test_rmse_and_serious_counts_use_the_delivered_series(rows):
    stations = rows("stations.csv")
    windows = dict(history7=PANELS[:7], reserve2=PANELS[7:], all9=PANELS)
    for r in rows("summary.csv"):
        scope = windows.get(r["scope"], (r["scope"],))
        group = [s for s in stations if s["scope"] in scope and s["version"] == r["version"]]
        assert len(group) == sum(EXPECTED[p] for p in scope)
        assert len(group) == int(r["controls_checked"]) == int(r["fingerprint_checked"])
        assert int(r["days"]) == len(group) * 60
        for key in ("products", "dynamic_products", "trial_only", "delivery_changed_days",
                    "delivery_improved", "delivery_ordinary_worse", "delivery_high_worse",
                    "delivery_ordinary_severe", "delivery_high_severe"):
            assert sum(int(s[key]) for s in group) == int(r[key])
        mse = math.fsum(float(s["delivery_rmse"]) ** 2 for s in group) / len(group)
        assert math.sqrt(mse) == pytest.approx(float(r["delivery_rmse"]), abs=1e-12)

def test_transition_matches_previous_version_and_trial_evidence():
    def load(folder, file):
        with (BASE / folder / file).open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    previous = load("pm_direction", "stations.csv")
    new = load("pm_bands", "stations.csv")
    def by_scope(rows, version):
        return {(r["scope"], r["aqs"]): {k: v for k, v in r.items() if k != "version"}
                for r in rows if r["version"] == version}
    assert by_scope(previous, "new") == by_scope(new, "old")
    trials = load("pm_bands", "prior_trials.csv")
    prior = load("pm_direction", "routes.csv")
    expected = {(r["panel"], r["aqs"]) for r in prior
                if r["verdict"] == "DYNAMIC_VALIDATED" and r["trial"] == "True"}
    assert len(trials) == 2 * len(expected)
    for phase in ("selection", "confirmation"):
        selected = [r for r in trials if r["phase"] == phase]
        assert {(r["panel"], r["aqs"]) for r in selected} == expected
        for r in selected:
            values = [float(r[f"rmse_change_{i}"]) for i in (1, 2, 3)]
            assert sum(values) / 3 == pytest.approx(float(r["mean_change"]))
            if phase == "confirmation":
                assert float(r["interval_upper"]) == 0 and r["stable_gain"] == "False"

    peaks = load("pm_bands", "high_days.csv")
    for r in peaks:
        obs, bg = float(r["observed"]), float(r["background"])
        assert obs >= float(r["train_p90"])
        for tag in ("e8a7387", "d19fd8e", "current"):
            excess = abs(float(r["out_" + tag]) - obs) - abs(bg - obs)
            assert excess == pytest.approx(float(r["excess_" + tag]))
    totals = load("pm_bands", "summary.csv")
    for version, tag in (("old", "d19fd8e"), ("new", "current")):
        row = next(r for r in totals if r["version"] == version and r["scope"] == "all9")
        assert sum(float(r["excess_" + tag]) > 1.e-6 for r in peaks) == int(row["delivery_high_worse"])
