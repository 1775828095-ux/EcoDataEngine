"""Offline validation against the archived 2020 SWAT+ receipts, not a new hydrologic year."""
import csv
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "docs/validation/downstream/followup"


def rows(file):
    with (ROOT / file).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_grid_source_and_historic_years_remain_separate():
    grids = rows("swat8/sources.csv")
    paths = {r["file"] for r in grids if "/2022_02_archive_grids/" in r["url"]}
    keys = ("nh4_ww", "no3_ww", "nred_dw", "noxi_dw", "precip_ww")
    assert paths == {f"{k}-{y}.zip" for y in (2000, 2015, 2020) for k in keys}
    assert len({r["sha256"] for r in grids}) == len(grids) == 16
    fields = rows("swat8/historical.csv")
    assert len(fields) == len({(r["zone"], r["year"], r["field"]) for r in fields}) == 240
    for item in fields:
        assert float(item["epa"]) >= 0
        if item["year"] == "2020":
            assert item["nam"] == item["match"] == ""
        else:
            assert item["match"] == str(round(float(item["epa"]), 3) == float(item["nam"])) == "False"


def test_replay_retains_control_and_native_scoring():
    old = {r["arm"]: r for r in rows("swat6/receipts.csv") if r["scenario"] == "area_total"}
    new = rows("swat8/receipts.csv")
    assert len(new) == 5 and {r["arm"] for r in new} == set(old)
    for run in new:
        reference = old[run["arm"]]
        assert run["exit"] == "0" and run["scenario"] == "v2022.02_area_total"
        assert run["atmo_sha256"] != reference["atmo_sha256"]
        for k in ("engine_sha256", "observations_sha256", "policy_sha256", "channel", "site"):
            assert run[k] == reference[k]
    before = {r["arm"]: r for r in rows("swat6/scores.csv") if r["scenario"] == "area_total"}
    scores = rows("swat8/scores.csv")
    assert len(scores) == 5 and {r["arm"] for r in scores} == set(before)
    for result in scores:
        ref = before[result["arm"]]
        assert result["n"] == ref["n"] == "354"
        assert 0 < int(result["unequal_days"]) < 366
        assert float(result["delta_rmse"]) == pytest.approx(float(result["rmse"]) - float(ref["rmse"]))
