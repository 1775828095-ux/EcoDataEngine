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
