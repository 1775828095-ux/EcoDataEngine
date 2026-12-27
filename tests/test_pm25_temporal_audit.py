"""Recompute the cross-window PM2.5 evidence from joined per-station scores."""
import csv
import math
from pathlib import Path

import pytest

from tools.downstream.pm25_temporal_audit import PANELS, EXPECTED, measure


DATA = Path(__file__).resolve().parents[1] / "docs/validation/downstream/followup/pm_temporal"


def read(name):
    with (DATA / name).open(encoding="utf8", newline="") as file:
        return list(csv.DictReader(file))


def test_no_unverified_release_or_reused_cohort():
    pairs = read("stations.csv")
    keys = {(row["version"], row["scope"], row["aqs"]) for row in pairs}
    assert len(keys) == len(pairs) == 2 * sum(EXPECTED.values())
    for row in pairs:
        assert ("new", row["scope"], row["aqs"]) in keys
        assert ("old", row["scope"], row["aqs"]) in keys
        assert row["days"] == "60" and len(row["aqs"]) == 9
        assert row["controls_checked"] == row["fingerprint_checked"] == "1"
        assert int(row["products"]) + int(row["trial_only"]) <= 1
        if row["dynamic_products"] == "1":
            assert row["verdict"] == "DYNAMIC_VALIDATED" and row["products"] == "1"
        if row["products"] == "0":
            assert float(row["delivery_rmse"]) == float(row["background_rmse"])


def test_pooled_rmse_and_rates_are_reproducible():
    pairs = read("stations.csv")
    groups = {panel: [panel] for panel in PANELS}
    groups.update(history7=PANELS[:7], reserve2=PANELS[7:], all9=PANELS)
    totals = read("summary.csv")
    assert len(totals) == 2 * len(groups)
    for row in totals:
        panels = groups[row["scope"]]
        sites = [s for s in pairs if s["version"] == row["version"] and s["scope"] in panels]
        assert len(sites) == sum(EXPECTED[p] for p in panels)
        assert len({s["aqs"] for s in sites}) == int(row["stations"])
        for field in ("days", "windows", "products", "dynamic_products", "trial_only",
                      "delivery_multiple", "delivery_high_severe", "delivery_ordinary_severe",
                      "delivery_ordinary_worse", "candidate_high_severe", "candidate_ordinary_severe"):
            assert sum(int(s[field]) for s in sites) == int(row[field])
        for field in ("candidate_rmse", "delivery_rmse", "background_rmse", "idw_rmse"):
            sse = math.fsum(float(s[field])**2 * int(s["days"]) for s in sites)
            assert math.sqrt(sse / int(row["days"])) == pytest.approx(float(row[field]), abs=1e-12)


def test_audit_rejects_mislabelled_output_and_severe_days():
    days = [dict(day=str(i), observed="1", candidate="2.5", background="2", delivered="2", idw="2",
                 route="idw", high="False", train_p90="3", product="False", background_rmse="1",
                 allowance=".2", excess=".5", severe="True") for i in range(60)]
    metadata = dict(product="False", trial="True", verdict="DYNAMIC_VALIDATED")
    counts = measure("site", metadata, days)
    assert counts["candidate_ordinary_severe"] == 60 and not counts["delivery_ordinary_severe"]
    bad = [dict(x) for x in days]
    bad[-1]["delivered"] = "2.5"
    with pytest.raises(ValueError, match="Delivery mismatch"):
        measure("site", metadata, bad)
    days[0]["severe"] = "False"
    with pytest.raises(ValueError, match="Severity mismatch"):
        measure("site", metadata, days)


def test_frozen_routes_match_disk_receipts_and_release_flags():
    pairs = {(r["scope"], r["aqs"]): r for r in read("stations.csv") if r["version"] == "new"}
    logs = read("routes.csv")
    assert len(logs) == len(pairs)
    assert {(r["panel"], r["aqs"]) for r in logs} == pairs.keys()
    for item in logs:
        score = pairs[item["panel"], item["aqs"]]
        assert item["verdict"] == score["verdict"]
        assert (item["product"] == "True") == (score["products"] == "1")
        assert (item["trial"] == "True") == (score["trial_only"] == "1")
        assert item["sealed_check"] == ("OK" if item["panel"] == "pm25main" else "not_run")
        if item["product"] == "True" or item["trial"] == "True":
            filename = "regime_product.nc" if item["product"] == "True" else "regime_trial.nc"
            assert item["artifact"] == filename
            assert float(item["replayed_rows"]) == float(item["checked_rows"]) + 60
        else:
            assert not item["artifact"]


def test_expanded_controls_are_a_separate_paired_experiment():
    primary = {r["aqs"]: r for r in read("routes.csv") if r["panel"] == "pm25main"}
    arm = read("day_graphs.csv")
    assert len(arm) == len(primary) and {r["aqs"] for r in arm} == primary.keys()
    omitted = [r for r in arm if r["reason"]]
    assert len(omitted) == 1 and omitted[0]["aqs"] == "380530002"
    assert not omitted[0]["delivered"] and not omitted[0]["product"]
    evaluated = [r for r in arm if not r["reason"]]
    for item in evaluated:
        assert item["fingerprint"] == primary[item["aqs"]]["key"]
        assert float(item["overlap"]) == 0
        assert float(item["graphs"]) > 0
        assert float(item["local_scored"]) <= float(item["local_attempts"])
        if item["product"] != "True":
            assert item["delivered"] == item["base"]
        else:
            assert item["delivered"] == item["candidate"] and item["trial"] == "False"
    assert [r["aqs"] for r in evaluated if r["control_unavailable"]] == ["480271045"]
    assert sum(r["product"] == "True" and r["verdict"] == "DYNAMIC_VALIDATED" for r in evaluated) == 2
    rmse = math.sqrt(math.fsum(float(r["delivered"])**2 for r in evaluated) / len(evaluated))
    assert rmse == pytest.approx(4.065296869629263, abs=1.e-10)
