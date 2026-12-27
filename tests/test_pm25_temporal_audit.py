"""Recompute the cross-window PM2.5 evidence from joined per-station scores."""
import csv
import math
from pathlib import Path

import pytest

from tools.downstream import pm25_temporal_audit as audit
from tools.downstream.pm25_temporal_audit import PANELS, EXPECTED, measure


DATA = Path(__file__).resolve().parents[1] / "docs/validation/downstream/followup/pm_temporal"


def read(name):
    with (DATA / name).open(encoding="utf8", newline="") as file:
        return list(csv.DictReader(file))


def _write_window(root, panel, monkeypatch):
    """One uniform release, with a distinct target and a full 60-day holdout."""
    monkeypatch.setitem(EXPECTED, panel, 1)
    folder = root / panel
    folder.mkdir()
    identity = dict(aqs=f"{PANELS.index(panel) + 1:09d}", site="site", year="2020")
    stage = dict(**identity, verdict="UNIFORM_VALIDATED", product=True, trial=False,
                 review_global=0.7, review_fixed=1, review_dynamic=0.7, key="locked", three_way="uniform")
    audit.save(folder / "sites.csv", [stage])
    audit.save(folder / "stages.csv", [stage])
    audit.save(folder / "roster.csv", [dict(**identity, role=r) for r in ("target", "a", "b")])
    audit.save(folder / "daily.csv", [
        dict(**identity, day=f"{i:02}", observed=1, background=2, idw=1.7, candidate=1.7,
             delivered=1.7, product=True, route="idw", high=False, train_p90=3,
             background_rmse=1, allowance=0.2, excess=-0.3, severe=False)
        for i in range(60)])
    audit.save(folder / "exports.csv", [dict(**identity, artifact="regime_product.nc",
                                            checked_rows=10, replayed_rows=70)])


def test_history7_limits_scores_and_receipts_even_with_reserve_data(tmp_path, monkeypatch):
    for panel in PANELS:
        _write_window(tmp_path, panel, monkeypatch)
    for name, kwargs, selected, totals in (
        ("seven", {"history7": True}, PANELS[:7], ["history7"]),
        ("default", {}, PANELS, ["history7", "reserve2", "all9"]),
    ):
        out = tmp_path / name
        rows = audit.run(tmp_path, tmp_path, out=out, strict=True, strict_controls=True,
                         with_routes=True, **kwargs)
        assert [r["scope"] for r in rows if r["version"] == "new"] == [*selected, *totals]
        assert rows[-1]["days"] == len(selected) * 60
        assert rows[-1]["products"] == len(selected) and not rows[-1]["dynamic_products"]
        assert {r["scope"] for r in audit.read(out / "stations.csv")} == set(selected)
        assert [r["panel"] for r in audit.read(out / "routes.csv")] == list(selected)


def test_history7_still_requires_complete_windows_controls_and_receipts(tmp_path, monkeypatch):
    for panel in PANELS[:6]:
        _write_window(tmp_path, panel, monkeypatch)
    opts = dict(out=tmp_path / "out", strict=True, strict_controls=True, with_routes=True, history7=True)
    with pytest.raises(ValueError, match="Missing windows.*older"):
        audit.run(tmp_path, tmp_path, **opts)
    _write_window(tmp_path, PANELS[6], monkeypatch)
    audit.run(tmp_path, tmp_path, **opts)
    with pytest.raises(ValueError, match="Missing windows.*back5.*back6"):
        audit.run(tmp_path, tmp_path, strict=True)
    folder = tmp_path / PANELS[6]
    stage = audit.read(folder / "stages.csv")[0]
    for name in ("sites.csv", "stages.csv"):
        audit.save(folder / name, [dict(stage, review_global="")])
    with pytest.raises(ValueError, match="Missing control scores"):
        audit.run(tmp_path, tmp_path, **opts)
    audit.save(folder / "stages.csv", [stage])
    receipt = audit.read(folder / "exports.csv")[0]
    audit.save(folder / "exports.csv", [dict(receipt, replayed_rows=69)])
    with pytest.raises(ValueError, match="Incorrect export receipt"):
        audit.run(tmp_path, tmp_path, **opts)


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
    assert not counts["delivery_improved"] and not counts["delivery_high_worse"]
    assert counts["delivery_sae"] == 60 and counts["candidate_sae"] == 90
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


def test_day_changes_use_delivery_and_separate_wrong_direction_from_overshoot():
    def row(target, value):
        return dict(background=4., observed=target, delivered=value, candidate=99.)
    before = [row(5., 4.), row(5., 5.), row(4., 4.), row(5., 2.), row(5., 2.), row(5., 4.)]
    after = [row(5., 3.), row(5., 7.), row(4., 3.), row(5., 3.), row(5., 5.), row(5., 4. - 1e-8)]
    assert audit.day_changes(before, after) == dict(
        common=1, added=3, removed=1, opposite=1, overshot=1, exact_background=1)
