"""Read-only checks on published transfer comparisons and frozen replays."""
import csv
from datetime import date, timedelta
import io
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import pandas as pd
import pytest

from tools.downstream import swat_policy_repeat as repeat, transfer_checks as transfer
from tools.downstream import transfer_figure, verify_followup


FOLDER = transfer.HERE / "followup"


def test_committed_transfer_tables_and_figure():
    transfer.main(False)
    svg = (FOLDER / "transfer.svg").read_text(encoding="utf8")
    ET.fromstring(svg)
    assert transfer_figure.draw() == svg
    for key in ("wrf", "swat", "air"):
        result = getattr(verify_followup, key)(FOLDER)
        assert result.to_csv(index=False, lineterminator="\n") == (FOLDER / (key+"_summary.csv")).read_text(encoding="utf8")


def test_identical_air_protocol_and_common_station_panel():
    def load(name):
        return json.loads((FOLDER / (name + "_report.json")).read_bytes())

    old, updated = (load(name) for name in ("after", "newest"))
    assert old["manifest"]["source"] == updated["manifest"]["source"]
    assert old["runs"] == updated["runs"]
    raw, profiles = [], []
    for version in ("before-extra", "updated-extra"):
        report = load(version)
        profiles.append(report["manifest"]["source"])
        data = pd.read_csv(FOLDER / (version + "_sites.csv"))
        raw.append(data.set_index(["year","site","mode","arm"]).sort_index())
        assert raw[-1].index.is_unique and len(data) == 35
        assert data.groupby(["year","site"]).size().eq(7).all()
        assert data.groupby(["year","site"]).base_rmse.nunique().eq(1).all()
        assert data.base_n.eq(60).all() and data.confirmation_n.eq(60).all()
        assert not data["product"].any() and data.default_rule_rmse.equals(data.base_rmse)
        assert data.default_rule_severe.eq(0).all()
        for record in report["runs"]:
            case = data.loc[(data.year == record["year"]) & data["mode"].eq(record["mode"]) &
                            data.arm.eq(record["arm"])]
            for key in ("base","candidate","idw","uniform","default_rule"):
                metric = record[key]
                assert len(case) * 60 == metric["records"]
                assert metric["severe"] == case[key+"_severe"].sum()
                assert metric["rmse"] == pytest.approx((case[key+"_rmse"].pow(2).mean())**.5, abs=1e-6)
    assert profiles[0] == profiles[1]
    assert load("updated-extra")["manifest"]["modules"] == updated["manifest"]["modules"]
    assert load("before-extra")["manifest"]["modules"] == load("before")["manifest"]["modules"]
    pd.testing.assert_frame_equal(raw[0][["base_rmse","idw_rmse"]], raw[1][["base_rmse","idw_rmse"]])


def test_swat_rejects_unapproved_changes_and_bad_dates(tmp_path):
    def attempt(day, delivered):
        out = io.StringIO()
        writer = csv.writer(out)
        writer.writerow(["date", *repeat.ARMS])
        for d in range(365):
            writer.writerow([date(2019,1,1)+timedelta(days=d if d else day), 1,2,3,4,delivered])
        content = out.getvalue().encode()
        (tmp_path / "zone.csv").write_bytes(content)
        result = repeat.forcing(tmp_path, "zone", dict(application_year=2019, accepted=False,
                                                       sha256=repeat.digest(content)), 2019)
        return result
    assert len(attempt(0, 1)) == 365
    with pytest.raises(ValueError, match="Unapproved"):
        attempt(0, 2)
    with pytest.raises(ValueError, match="calendar"):
        attempt(1, 1)


def test_missing_gauges_match_exclusions():
    checked = json.loads((FOLDER / "usgs_missing.json").read_bytes())
    cases = transfer.rows("swat/calendar/2014/cases.csv")
    assert {r["site"] for r in cases if r["status"] == "no_verified_gauge_series"} == {
        r["site"] for r in checked if r["returned"] == 0}
    assert len(checked) == 4

@pytest.mark.parametrize("year,accepted,trial,changed,fresh", [(2014,43,69,4038,5),(2019,45,70,4269,2)])
def test_swat_two_year_forcing_and_native_repeat(year, accepted, trial, changed, fresh):
    summary = pd.read_csv(FOLDER / f"repeat_{year}.csv", dtype={"huc":str}).set_index("huc")
    path = repeat.SOURCE / str(year)
    def table(name):
        return pd.read_csv(path / name, dtype={"huc":str, "site":str})
    zones = table("zone_audit.csv").groupby("huc")
    assert len(summary) == 30 and summary.index.is_unique and summary.year.eq(year).all()
    assert (summary.old_policy_sha256 == summary.new_policy_sha256).all()
    assert summary.forcing_values.sum() == 2118825 and summary.decision_changes.eq(0).all()
    for col in repeat.ARMS:
        assert summary[col+"_differences"].eq(0).all()
    for col, expected in [("zones", zones.size()), ("accepted", zones.accepted.sum()),
                          ("trial", zones.trial.sum()), ("delivered_zone_days", zones.changed_days.sum())]:
        pd.testing.assert_series_equal(summary[col], expected, check_names=False)
    assert tuple(summary[["accepted","trial","delivered_zone_days"]].sum()) == (accepted,trial,changed)

    huc = "07140103"
    audit = pd.read_csv(FOLDER / f"rerun_{year}_model_audit.csv", dtype={"huc":str, "site":str})
    assert audit.exit.eq(0).all() and (~audit.previous_verified_control).sum() == fresh
    assert audit.policy_sha256.eq(summary.loc[huc,"new_policy_sha256"]).all()
    old = table("receipts.csv")
    for frame in (audit, old.loc[old.huc.eq(huc)].copy()):
        assert len(frame) == 5
    pd.testing.assert_frame_equal(audit.drop(columns="log_sha256"),
        old.loc[old.huc.eq(huc)].drop(columns="log_sha256").reset_index(drop=True))

    panel = pd.read_csv(FOLDER / f"rerun_{year}_pairs.csv")
    assert panel.date.tolist() == pd.date_range(f"{year}-01-01", periods=365).strftime("%Y-%m-%d").tolist()
    paired = panel.loc[panel.eligible == 1]
    scores = table("scores.csv").query("huc == @huc").set_index("arm")
    for arm in repeat.ARMS:
        row = scores.loc[arm]
        assert row.n == len(paired)
        assert row.rmse == pytest.approx(((paired[arm] - paired.observed)**2).mean()**.5)
        assert row.peak_error_m3s == pytest.approx(paired[arm].max()-paired.observed.max())
        assert row.peak_lag_days == paired[arm].idxmax()-paired.observed.idxmax()
