import json

import pandas as pd
import pytest

from tools.downstream import cmaq17_sources as source


def test_12us1_build_and_small_domain_are_separate():
    build = json.loads((source.HERE / "air17/cmaq_build.json").read_bytes())
    assert build["sha256"] == source.DIGEST
    assert build["bytes"] == source.SIZE and build["members"] == 294
    assert set(build["checked_members_sha256"]) == set(source.REQUIRED)
    assert "mechanism cb6r3_ae7_aq;" in build["cfg"] and "Module depv/stage;" in build["cfg"]
    assert not build["compiled"] and build["native_runs"] == 0
    assert build["benchmark"]["source"] != build["cgrid"]["source"]
    assert "CMAQv5.3.2_Benchmark_2Day_Input.tar.gz" in build["benchmark"]["names"]
    assert build["cgrid"]["visible_file_dates"] == [
        f"2018{month:02}{day:02}" for month in range(1, 13) for day in (1, 15)]
    with pytest.raises(ValueError, match="snapshot"):
        source.verify_build({}, b"partial")


def test_cmaq_alternate_dates_do_not_change_primary_targets():
    prior = json.loads((source.HERE / "cmaq7/restart.json").read_bytes())
    rows = pd.read_csv(source.HERE / "air17/cmaq_starts.csv", dtype={"file_date": str})
    assert len(rows) == 8 and set(rows.file_date) == set(source.ic.OBJECTS)
    assert set(rows.protocol_target) == {t.isoformat() for t in source.study.WINDOWS}
    by_date = {r["file"][-11:-3]: r for r in prior["records"]}
    for row in rows.itertuples():
        item = by_date[row.file_date]
        assert row.header_sha256 == item["header_sha256"] and row.start == item["start_utc"]
        assert row.protocol_target == item["target_utc"]
        assert row.offset_hours == item["offset_hours"] and row.action == item["action"]
        assert row.boundary_sample_checked and not row.full_restart
        assert row.holdout_sites == 9 and 0 <= row.holdout_complete <= row.holdout_with_hours <= 9
        assert row.holdout_complete * 24 <= row.holdout_hours <= row.holdout_with_hours * 24
        if row.file_date.endswith("01"):
            assert row.met_clock_checked and row.emissions_clock_checked
            assert row.offset_hours == 312 and row.action == "spin_up_required"
        else:
            assert not row.met_clock_checked and not row.emissions_clock_checked
            assert row.offset_hours == -24 and row.action == "reject_future"
