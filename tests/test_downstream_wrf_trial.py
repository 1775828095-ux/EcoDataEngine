"""Guard the W23 diagnostic boundary: separate weather events, files, and adoption."""
from copy import deepcopy
from datetime import datetime, timezone
import io
import tarfile

import pytest

from tools.downstream import wrf_cycle as cycle, wrf_portable as portable
from tools.downstream import wrf_trial as trial, wrf_trial_report as report


def test_source_dates_separate_failed_from_runnable():
    records = trial.report.read_json(trial.ORIGINS)
    assert set(records) == {"20230517", "20230817"}
    valid = {day for day, info in records.items() if datetime.fromisoformat(info["server_last_modified"])
             < datetime.strptime(day, "%Y%m%d").replace(tzinfo=timezone.utc)}
    assert valid == set(cycle.FOLLOWUP_DAYS)
    assert not valid.intersection((*cycle.CYCLES, *cycle.REVIEW_DAYS))
    assert not set(records).intersection(cycle.REVIEW_DAYS)


def test_locked_candidate_cannot_become_default():
    frozen = dict(trial.reviewed.locked_decision()["decision"], changed_cells=0)
    trial.require_trial(frozen)
    for updates in ({"changed_cells": 1}, {"checks": {}}, {"default": "platform_fusion"},
                    {"selected_share": .5}):
        with pytest.raises(ValueError, match="unadopted"):
            trial.require_trial(dict(frozen, **updates))
    other = deepcopy(frozen)
    other["checks"]["GFS"]["recommended"] = True
    with pytest.raises(ValueError, match="unadopted"):
        trial.require_trial(other)


def test_trial_uses_private_solver_archive(tmp_path):
    assert "for arm in trial;" in portable.TRIAL
    assert "trial" not in portable.REVIEW
    assert "platform" not in portable.TRIAL
    with tarfile.open(tmp_path/"seed.tar", "x") as f:
        item = tarfile.TarInfo("platform/namelist.input")
        item.size = 1
        f.addfile(item, io.BytesIO(b"x"))
    with pytest.raises(ValueError, match="unexpected update"):
        portable.seed(tmp_path/"private.tar", tmp_path, "trial")
    for mode in ({}, {"trial_run": tmp_path/"trial.tar", "reviewed": True}):
        with pytest.raises(ValueError, match="separate diagnostic"):
            trial.update.verify_targets({}, {}, None, None, None, None, trial.ARMS, **mode)


def test_no_weather_duplication_or_imputed_improvements():
    assert report.delta("", "1") == ""
    assert report.delta("1.00001", "1.00000") == "0.00001"
    assert report.delta("1", "1") == "0.00000"
    result = report.counts([dict(delta_K=v) for v in ("", "0", "-0.5", ".25")], "K")
    assert result == dict(scored=3, missing=1, improved=1, unchanged=1, worse=1, mean_delta="-0.0833333")
    sample = [dict(cycle=d, role="new" if d in cycle.FOLLOWUP_DAYS else "archived", arm=arm, qc=qc,
                   rmse_C="1", rmse_m_s="2", rmse_K="3")
              for d in report.DAYS for arm in trial.ARMS for qc in report.QUALITY]
    _, summary = report.differences(sample)
    assert len(summary) == 24
    assert all(r["scored"] == (1 if r["role"] == "new" else 3) for r in summary)


def test_guest_rejects_mismatched_mode_and_incomplete_run_count(tmp_path):
    log = tmp_path/"run.log"
    log.write_text(f"EDE_WRF_DAY {trial.DAY} mode trial script SHA256 X\n"
                   "Completed real\nCompleted wrf\nGUEST_EXIT=0\n", encoding="utf8")
    (tmp_path/"run.tar").write_bytes(b"not a solve")
    with pytest.raises(ValueError, match="missing native"):
        trial.check_guest(tmp_path, "review", 3)
    with pytest.raises(ValueError, match="missing native"):
        trial.check_guest(tmp_path, "trial", 2)

def test_extra_processes_have_their_own_version_pins():
    evidence = trial.report.read_json(trial.reviewed.DOC/"trial_extra_inputs.json")
    assert evidence["review_sha256"] == trial.reviewed.LOCK_SHA256
    assert evidence["protocol_sha256"] == trial.archive.sha(trial.reviewed.DOC/"trial_extra_protocol.md")
    cases = evidence["cases"]
    assert set(cases) == {"20230601", "20230901", "20231201"}
    assert not set(cases).intersection((*cycle.CYCLES, *cycle.REVIEW_DAYS, *cycle.FOLLOWUP_DAYS))
    assert cases["20230601"]["status"] == "FAILED_OISST_VINTAGE"
    assert cases["20230601"]["GFS"] == []
    assert cycle.EXTRA_DAYS == ("20230901", "20231201")
    for day in cycle.EXTRA_DAYS:
        assert cases[day]["status"] == "INPUTS_VERIFIED"
        assert [(r["lead_hours"], r["records_checked"]) for r in cases[day]["GFS"]] == [(0, 171), (3, 171)]
        assert datetime.fromisoformat(cases[day]["origin"]["server_last_modified"]) < datetime.strptime(
            day, "%Y%m%d").replace(tzinfo=timezone.utc)


def test_published_trial_counts_match_scores_and_original_delivery():
    docs = trial.reviewed.DOC
    scores = trial.report.read_rows(docs/"trial_metrics.csv")
    rows, summary = report.differences(scores)
    assert rows == trial.report.read_rows(docs/"trial_deltas.csv")
    assert [{k: str(v) for k, v in r.items()} for r in summary] == trial.report.read_rows(docs/"trial_summary.csv")
    for day in report.DAYS:
        metrics = [s for s in scores if s["cycle"] == day and s["qc"] == "passed"]
        lookup = {s["arm"]: s for s in metrics}
        assert set(lookup) == set(trial.ARMS)
        for unit in report.UNITS:
            assert lookup["platform"]["rmse_"+unit] == lookup["single"]["rmse_"+unit]
    assert all(x["unchanged"] == x["scored"] for x in summary
               if x["arm"] == "platform" and x["reference"] == "single")


def test_extra_reports_do_not_count_archived_replays_as_new():
    days = (*report.DAYS, *cycle.EXTRA_DAYS)
    rows = [dict(cycle=d, role="paired_diagnostic" if d in cycle.REVIEW_DAYS else "new_weather_process",
                 arm=a, qc="passed", rmse_C="2", rmse_K="1", rmse_m_s="3")
            for d in days for a in trial.ARMS]
    delta, summary = report.differences(rows, days)
    assert len(delta) == 4 * len(days)
    assert {s["role"] for s in summary} == {"paired_diagnostic", "new_weather_process"}
    assert all(s["scored"] == 3 for s in summary)


@pytest.mark.parametrize("prefix,days", [("trial_", report.DAYS), ("trial_extra_", cycle.EXTRA_DAYS)])
def test_station_and_buoy_rmse_can_be_recomputed_without_native_archives(prefix, days):
    """Recheck the exported scores using only the repository's station-level records."""
    from math import sqrt

    def read(name):
        return trial.report.read_rows(trial.reviewed.DOC / (prefix + name + ".csv"))

    metrics, pairs, buoys = read("metrics"), read("pairs"), read("sst_pairs")
    assert {r["cycle"] for r in metrics} == set(days)
    assert len(metrics) == len(days) * len(trial.ARMS) * len(report.QUALITY)
    for day in days:
        label = cycle.cycle_label(day) + "_update_"
        original = [p for p in pairs if p["case"] == label + "single"]
        water = [p for p in buoys if p["cycle"] == day]
        assert len(water) == len({p["station"] for p in water})
        for arm in trial.ARMS:
            key = label + arm
            arm_rows = [p for p in pairs if p["case"] == key]
            trial.reviewed.retro.same_pairs(original, arm_rows)
            trial.report.check(metrics, pairs, key)
            passed, = [m for m in metrics if m["case"] == key and m["qc"] == "passed"]
            assert int(passed["buoys"]) == len(water)
            squared = [(float(p[arm + "_K"]) - float(p["observed_K"]))**2 for p in water]
            assert float(passed["rmse_K"]) == pytest.approx(sqrt(sum(squared) / len(water)), abs=5.001e-6)
    deltas, summary = report.differences(metrics, days)
    assert deltas == read("deltas")
    assert [{k: str(v) for k, v in row.items()} for row in summary] == read("summary")
