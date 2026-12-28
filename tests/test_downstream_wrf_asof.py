"""Physical and temporal controls for the archived WRF SST verification."""
from datetime import datetime, timezone

import pytest

from tools.downstream import wrf_asof as asof


START = datetime(2023, 12, 31)
VALID = dict(time_coverage_start="2023-12-15T00:00:00Z", time_coverage_end="2023-12-15T23:59:59Z",
             date_created="2023-12-30T09:14:00Z", date_modified="2023-12-30T09:14:00Z")


def test_time_cutoff_checks_revision_and_timezones():
    actual = asof.check_times(VALID, START)
    assert actual == asof.check_times(dict(VALID, date_modified="2023-12-30T17:14:00+08:00"),
                                      START.replace(tzinfo=timezone.utc))
    assert actual["time_coverage_end"] == "2023-12-15T23:59:59+00:00"


@pytest.mark.parametrize("key", asof.TIMES)
def test_absent_naive_or_future_time_evidence_stops_run(key):
    for value in (None, "2023-12-30T09:14:00", "2023-12-31T00:00:00Z", "2024-01-01T02:00:00Z"):
        with pytest.raises(ValueError):
            asof.check_times(dict(VALID, **{key: value}), START)


def test_previous_day_observation_with_future_production_is_blocked():
    late = dict(time_coverage_start="2023-12-30T00:00:00Z", time_coverage_end="2023-12-30T23:59:59Z",
                date_created="2024-01-14T00:00:00Z", date_modified="2024-01-14T00:00:00Z")
    with pytest.raises(ValueError, match="production"):
        asof.check_times(late, START)


def test_cannot_switch_to_off_protocol_date_or_reversed_times():
    with pytest.raises(ValueError, match="preregistered"):
        asof.check_times(VALID, datetime(2024, 1, 1))
    with pytest.raises(ValueError, match="chronology"):
        asof.check_times(dict(VALID, date_created="2023-12-30T10:00:00Z"), START)


def test_misdated_source_is_rejected_before_opening_wrf(monkeypatch, tmp_path):
    monkeypatch.setattr(asof.baseline, "START", START)
    with pytest.raises(ValueError, match="preregistered"):
        asof.prepare(tmp_path, tmp_path/"oisst-avhrr-v02r01.20231231.nc", tmp_path/"result")
    assert not (tmp_path/"result").exists()


def test_pinned_origin_cannot_be_substituted_or_dated_after_initialization(monkeypatch, tmp_path):
    import json

    path = tmp_path/"oisst-avhrr-v02r01.20231215.nc"
    path.write_bytes(b"fixture")
    day = datetime(2023, 12, 15)
    manifest = tmp_path/"origin.json"
    origin = dict(source=asof.SOURCE+"202312/"+path.name, sha256="original", bytes=7,
                  server_last_modified="2023-12-30T12:00:00+00:00")
    manifest.write_text(json.dumps({"20231231": origin}), encoding="utf8")
    monkeypatch.setattr(asof, "EVIDENCE", manifest)
    assert asof.check_archive(day, path, "original", VALID) == origin["server_last_modified"]
    with pytest.raises(ValueError, match="source version"):
        asof.check_archive(day, path, "other", VALID)
    origin["server_last_modified"] = "2023-12-31T00:30:00+00:00"
    manifest.write_text(json.dumps({"20231231": origin}), encoding="utf8")
    with pytest.raises(ValueError, match="origin timestamp"):
        asof.check_archive(day, path, "original", VALID)


def test_station_snapshot_reused_by_all_three_arms(monkeypatch, tmp_path):
    calls = []

    def get_obs(path, station, start, end):
        calls.append(station)
        return {"passed": []}

    monkeypatch.setattr(asof.archive, "observations", get_obs)
    snapshot = asof.baseline.site_observations(tmp_path)
    for arm in asof.update.ARMS:
        pairs, summary = asof.baseline.station_pairs({}, tmp_path, arm, observations=snapshot)
        assert not pairs and all(row["paired"] == 0 for row in summary)
    assert calls == list(asof.archive.SITES)


def test_wait_for_resources_retains_threshold_and_deadline(monkeypatch):
    from tools.downstream import wrf_portable as runner

    samples = iter((3071, 3071, 3072, 3071))
    waits = []
    monkeypatch.setattr(runner, "available_memory", lambda: next(samples))
    monkeypatch.setattr(runner.time, "monotonic", lambda: 10)
    monkeypatch.setattr(runner.time, "sleep", waits.append)
    with pytest.raises(RuntimeError, match="insufficient"):
        runner.ensure_memory()
    runner.ensure_memory(12)
    assert waits == [2]
    with pytest.raises(RuntimeError, match="insufficient"):
        runner.ensure_memory(10)


def test_report_rejects_partial_or_rewritten_metrics(tmp_path, monkeypatch):
    import json
    import csv

    day = "20231231"
    monkeypatch.setattr(asof, "CYCLES", (day,))
    folder = tmp_path/day/"metrics"
    folder.mkdir(parents=True)
    cases = {arm: {"vs_single": {"end": {v: {"nonzero": 0 if arm == "single" else 1}
                                        for v in ("SST", "T2", "U10", "V10")}}}
             for arm in asof.update.ARMS}
    data = folder/"update.json"
    data.write_text(json.dumps({"cases": cases}), encoding="utf8")
    scores = folder/"update_metrics.csv"
    rows = [dict(case="W23_1231_update_"+arm, qc=qc) for arm in cases
            for qc in ("blank", "passed", "additional_good")]
    evidence = json.loads(asof.EVIDENCE.read_text(encoding="utf8"))
    info = dict(VALID, cycle="2023-12-31T00:00:00Z", protocol="asof_persistence_v1",
                evidence_role="held_out", response_passed=True, producer_cutoff_passed=True,
                issues=[], used_station_values_for_selection=False, reviewed_fusion=False,
                oisst_sha256=evidence[day]["sha256"], retained_cycle_sha256=asof.archive.sha(data))

    def write_metrics(records):
        asof.archive.write_rows(scores, records)
        info["paired_scores_sha256"] = asof.archive.sha(scores)
        (folder/"asof.json").write_text(json.dumps(info), encoding="utf8")

    output = tmp_path/"report.csv"
    write_metrics(rows[:-1])
    with pytest.raises(ValueError, match="missing arm"):
        asof.report(tmp_path, output)
    write_metrics(rows)
    asof.report(tmp_path, output)
    with output.open(encoding="utf8", newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 9
    asof.archive.write_rows(scores, rows[:-1])
    with pytest.raises(ValueError, match="changed scores"):
        asof.report(tmp_path, tmp_path/"edited.csv")


def test_held_out_day_cannot_be_prepared_on_same_day_path(monkeypatch, tmp_path):
    monkeypatch.setattr(asof.retro, "DAY", asof.HOLDOUT_DAY)
    with pytest.raises(ValueError, match="held-out cycle"):
        asof.retro.prepare(None, None, None, tmp_path)
