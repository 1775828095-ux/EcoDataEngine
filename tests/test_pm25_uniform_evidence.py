"""Cross-check the public comparison against actual station decisions."""
import csv
import math
from pathlib import Path

import pytest

from tools.downstream.pm25_temporal_audit import EXPECTED, PANELS

BASE = Path(__file__).resolve().parents[1] / "docs/validation/downstream/followup/pm_uniform"


def read(name):
    with (BASE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_uniform_history7_rollups_are_same_cohort_and_reproducible():
    panels = PANELS[:7]
    pairs = read("stations.csv")
    totals = read("summary.csv")
    assert len(totals) == 2 * (len(panels) + 1)
    by_station = {(item["scope"], item["aqs"], item["version"]): item for item in pairs}
    assert len(by_station) == len(pairs) == 2 * sum(EXPECTED[p] for p in panels)
    for row in totals:
        wanted = panels if row["scope"] == "history7" else (row["scope"],)
        group = [r for r in pairs if r["version"] == row["version"] and r["scope"] in wanted]
        assert int(row["windows"]) == len(group) == sum(EXPECTED[p] for p in wanted)
        assert len(group) == int(row["controls_checked"]) == int(row["fingerprint_checked"])
        assert len(group) * 60 == int(row["days"])
        for key in ("products", "dynamic_products", "trial_only", "delivery_changed_days",
                    "delivery_improved", "delivery_ordinary_worse", "delivery_high_worse",
                    "delivery_ordinary_severe", "delivery_high_severe"):
            assert sum(int(r[key]) for r in group) == int(row[key])
        for label in ("background", "idw", "delivery", "candidate"):
            mse = math.fsum(float(r[label + "_rmse"])**2 for r in group) / len(group)
            assert math.sqrt(mse) == pytest.approx(float(row[label + "_rmse"]), abs=1e-12)
            mae = math.fsum(float(r[label + "_mae"]) for r in group) / len(group)
            assert mae == pytest.approx(float(row[label + "_mae"]), abs=1e-12)
    records = read("routes.csv")
    assert len(records) == len(pairs) // 2 == len({(r["panel"], r["aqs"]) for r in records})
    for route in records:
        key = route["panel"], route["aqs"]
        new, old = (by_station[key + (ver,)] for ver in ("new", "old"))
        assert new["background_rmse"] == old["background_rmse"]
        assert route["verdict"] == new["verdict"]
        assert (route["product"] == "True") == bool(int(new["products"]))
        assert (route["trial"] == "True") == bool(int(new["trial_only"]))
        if route["panel"] == "pm25main":
            assert route["sealed_check"] == "OK"
        grouped = route["grouping_started"] == "True"
        assert grouped == bool(route["risk_candidate"]) == bool(route["risk_axis"])
        assert grouped == (route["route"] == "local_degradation")
        if int(new["dynamic_products"]):
            assert grouped
        if int(new["products"]):
            assert route["artifact"] == "regime_product.nc"
            assert int(float(route["idw_impact"])) in range(61)
        elif int(new["trial_only"]):
            assert route["artifact"] == "regime_trial.nc"
        else:
            assert not route["artifact"] and new["delivery_rmse"] == new["background_rmse"]
