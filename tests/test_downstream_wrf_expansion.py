"""Boundaries for the screened third W23 cohort and the resumable native queue."""
from datetime import datetime, timedelta, timezone
import json

import pytest

from tools.downstream import wrf_cycle as cycle, wrf_expansion as plan
from tools.downstream import wrf_expand_fetch as fetch, wrf_expand_batch as queue


def test_new_cycles_do_not_overlap_prior_weather_or_development():
    prior = (*cycle.CYCLES, *cycle.REVIEW_DAYS, *cycle.FOLLOWUP_DAYS, *cycle.EXTRA_DAYS)
    assert not set(plan.DAYS).intersection({"20230717", "20230817", "20230601"})
    dates = sorted(datetime.strptime(d,"%Y%m%d") for d in (*prior, *plan.DAYS))
    assert len(plan.DAYS) == len(set(plan.DAYS)) == 40
    assert min(b-a for a,b in zip(dates,dates[1:])) >= timedelta(days=7)
    assert plan.TARGET + len(prior)-len(cycle.CYCLES) == 30


def test_prior_sst_inputs_really_precede_earliest_case():
    history = json.loads((plan.DOC/"platform_history.json").read_text("utf8"))
    revisions = [p["source"]["server_last_modified"] for p in history["inventory"]
                 if p["status"] == "AVAILABLE" and not p["key"].startswith("2023")]
    revisions += [v["server_last_modified"] for d in history["gfs"].values() for v in d.values()]
    earliest = datetime.strptime(min(plan.DAYS), "%Y%m%d").replace(tzinfo=timezone.utc)
    assert max(map(datetime.fromisoformat, revisions)) < earliest


def test_screen_successes_follow_original_order_and_no_late_dates():
    pins = json.loads(plan.ORIGINS.read_text("utf8"))
    assert len(plan.eligible()) == 34 and set(plan.eligible()) == set(cycle.EXPANSION_DAYS)
    assert len([v for v in pins.values() if v["status"] == "FAILED_OISST_VINTAGE"]) == 5
    assert pins["20230531"]["status"] == "UNAVAILABLE"
    for day in plan.eligible():
        case = pins[day]
        start = datetime.strptime(day,"%Y%m%d").replace(tzinfo=timezone.utc)
        stamp = datetime.fromisoformat(case["server_last_modified"])
        assert datetime.fromisoformat(case["dates"]["date_modified"]) <= stamp < start
        assert datetime.fromisoformat(case["dates"]["time_coverage_start"]) == start-timedelta(days=16)


def test_changed_origins_fail_closed(tmp_path, monkeypatch):
    path = tmp_path/"origins.json"
    path.write_bytes(plan.ORIGINS.read_bytes().replace(b"UNAVAILABLE", b"ACCEPTED"))
    monkeypatch.setattr(plan,"ORIGINS",path)
    with pytest.raises(ValueError,match="changed"):
        plan.eligible()


def test_only_contiguous_selected_messages_are_merged(monkeypatch):
    monkeypatch.setattr(fetch,"BLOCK",6)
    rows = [dict(begin=i,end=i+2) for i in (0,3,6,15,18)]
    assert list(fetch.groups(rows)) == [rows[:2], rows[2:3], rows[3:]]


def test_failed_download_request_consumes_budget_on_resume(tmp_path,monkeypatch):
    monkeypatch.setattr(fetch,"MAX_REQUESTS",1)
    path = tmp_path/"requests.jsonl"
    fetch.Budget(path).debit("https://example.invalid", 20, "0-19")
    with pytest.raises(RuntimeError, match="allowance"):
        fetch.Budget(path).debit("https://example.invalid", 1, "0-0")


def test_four_arms_plus_original_baseline_remain_isolated(tmp_path):
    stages = queue.stage_list(tmp_path,"20230103",tmp_path/"weather",tmp_path/"buoys")
    assert [a for a,_,_ in stages] == ["forcing","single","default_input","trial_input",
                                       "review","trial","default_readback","trial_readback"]
    assert "20221218.nc" in str(stages[2][-1])
    assert stages[4][1] != stages[5][1]
    assert all("verify" not in command for _,_,command in stages[:6])


def test_cannot_request_excess_or_zero_cycles(tmp_path):
    for number in (0,plan.TARGET+1):
        with pytest.raises(ValueError, match="until"):
            queue.run(tmp_path,tmp_path,tmp_path,number)


def test_stop_marker_is_checked_before_any_download_or_solve(tmp_path, monkeypatch):
    (tmp_path / "STOP").touch()
    monkeypatch.setattr(queue.subprocess, "run", lambda *a, **k: pytest.fail("launched despite STOP"))
    with pytest.raises(RuntimeError, match="STOP"):
        queue.run_cycle(tmp_path, plan.eligible()[0], tmp_path, tmp_path)


def test_screened_out_day_never_downloads(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch.cycle, "DAY", "20230804")
    monkeypatch.setattr(fetch, "request", lambda *a, **k: pytest.fail("late SST caused GFS retrieval"))
    with pytest.raises(ValueError, match="vintage"):
        fetch.prepare(tmp_path)


def test_calendar_rotation_can_be_recreated_without_observations():
    prior = [datetime.strptime(d, "%Y%m%d") for d in
             (*cycle.CYCLES, *cycle.REVIEW_DAYS, *cycle.FOLLOWUP_DAYS, *cycle.EXTRA_DAYS)]
    months = [[] for _ in range(12)]
    for i in range(363):
        dt = datetime(2023, 1, 3)+timedelta(days=i)
        if dt.strftime("%m%d") in ("0601", "0717", "0817") or any(
                abs(dt-p) < timedelta(days=7) for p in prior):
            continue
        months[dt.month-1].append(dt.strftime("%Y%m%d"))
        prior.append(dt)
    order = [0,3,6,9,1,4,7,10,2,5,8,11]
    assert tuple(months[m][i] for i in range(6) for m in order if i < len(months[m])) == plan.DAYS


@pytest.mark.skipif(queue.os.name != "nt", reason="Windows file lock")
def test_resume_checks_old_receipts_before_new_solves(tmp_path, monkeypatch):
    days = plan.eligible()
    ready = tmp_path/days[0]/"trial/metrics/trial.json"
    ready.parent.mkdir(parents=True)
    ready.write_text("{}")
    events = []
    monkeypatch.setattr(queue, "audit", lambda root, day: events.append(("verify", day)))
    monkeypatch.setattr(queue, "run_cycle", lambda root, day, *_: events.append(("run", day)))
    queue.run(tmp_path, tmp_path, tmp_path, 2)
    assert events == [("verify", days[0]), ("run", days[1]), ("verify", days[1])]


def test_incomplete_solve_is_not_reused(tmp_path, monkeypatch):
    path = tmp_path/"single"
    path.mkdir()
    (path/"run.tar").write_bytes(b"incomplete")
    (path/"run.log").write_text("GUEST_EXIT=1\n")
    monkeypatch.setattr(queue, "stage_list", lambda *args: [("single", path/"run.tar", ())])
    monkeypatch.setattr(queue.shutil, "disk_usage", lambda *_: type("Quota", (), {"free": 64*1024**3}))
    with pytest.raises(ValueError, match="incomplete"):
        queue.run_cycle(tmp_path, plan.eligible()[0], tmp_path, tmp_path)
    assert (path/"run.tar").read_bytes() == b"incomplete"


def test_exported_weather_and_input_metrics_match_station_observations():
    from math import sqrt
    from tools.downstream import wrf_trial_report as report

    def read(name):
        return report.report.read_rows(plan.DOC/("expand_"+name+".csv"))

    inventory = read("cases")
    days = tuple(r["cycle"] for r in inventory if int(r["counted"]))
    assert days and days == plan.eligible()[:len(days)]
    assert tuple(r["cycle"] for r in inventory) == plan.DAYS
    proof = json.loads((plan.DOC/"expand_runs.json").read_text("utf8"))
    assert tuple(proof) == days
    metrics, pairs, water = read("metrics"), read("pairs"), read("sst_pairs")
    assert len(metrics) == len(days)*len(report.trial.ARMS)*len(report.QUALITY)
    for day in days:
        assert proof[day]["expansion_protocol_sha256"] == plan.PROTOCOL_HASH
        assert proof[day]["origin"] == json.loads(plan.ORIGINS.read_text("utf8"))[day]
        prefix = cycle.cycle_label(day)+"_update_"
        base = [p for p in pairs if p["case"] == prefix+"single"]
        buoys = [p for p in water if p["cycle"] == day]
        assert len(buoys) == len({p["station"] for p in buoys})
        for arm in report.trial.ARMS:
            case = prefix+arm
            report.trial.reviewed.retro.same_pairs(base, [p for p in pairs if p["case"] == case])
            report.report.check(metrics, pairs, case)
            score, = [r for r in metrics if r["case"] == case and r["qc"] == "passed"]
            assert len(buoys) == int(score["buoys"])
            if buoys:
                errors = [float(p[arm+"_K"])-float(p["observed_K"]) for p in buoys]
                assert float(score["rmse_K"]) == pytest.approx(
                    sqrt(sum(e**2 for e in errors)/len(errors)), abs=5.001e-6)
    deltas, summary = report.differences(metrics, days)
    assert deltas == read("deltas")
    assert [{k: str(v) for k, v in row.items()} for row in summary] == read("summary")
