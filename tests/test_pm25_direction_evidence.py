"""Validate the published comparison of daily PM2.5 errors."""

import csv
import math
from pathlib import Path

import pytest

from tools.downstream.pm25_temporal_audit import PANELS, EXPECTED

BASE = Path(__file__).resolve().parents[1] / "docs/validation/downstream/followup/pm_direction"


def rows(name):
    with (BASE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_changes_reconcile_by_station_and_window():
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


def test_rmse_and_serious_counts_use_the_delivered_series():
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
