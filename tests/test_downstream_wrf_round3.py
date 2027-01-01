"""Independent checks on the frozen W24 solver templates, raw pairs and decision."""
from datetime import datetime, timedelta
import json

import pytest

from tools.downstream import wrf_round3 as runner
from tools.downstream import wrf_round3_audit as audit
from tools.downstream import wrf_round3_sources as sources
from tools.downstream import wrf_round3_figures as figures

DOC = sources.DOC
DAYS = ("20240117","20240417","20240717")


def test_holdout_calendar_and_sites_are_disjoint():
    previous = [r["cycle"] for r in audit.read(runner.OLD.DOC/"paired_coverage.csv")]
    assert runner.selection(DOC)==DAYS
    assert len(previous)==len(set(previous))==30
    assert not set(previous).intersection(sources.DAYS)
    dates = [datetime.strptime(d,"%Y%m%d") for d in sorted(set(previous)|set(sources.DAYS))]
    assert min(y-x for x,y in zip(dates,dates[1:])) >= timedelta(days=7)
    assert len(set(sources.EXTRA)|set(sources.archive.SITES))==12
    assert len(set(sources.history.SITES))==45


def test_freeze_and_rejected_vintage_are_immutable(tmp_path):
    records = audit.load(DOC/"origins.json")
    assert records["20241017"]["status"]=="FAILED_OISST_VINTAGE"
    assert sum(item["status"]=="ACCEPTED" for item in records.values())==11
    records["20241017"]["status"]="ACCEPTED"
    (tmp_path/"origins.json").write_text(json.dumps(records),encoding="utf8")
    with pytest.raises(ValueError, match="fingerprint"):
        runner.selection(tmp_path)


def test_private_runner_uses_original_scoring_and_only_registered_year(tmp_path):
    runner.keep(tmp_path/"origins.json", (DOC/"origins.json").read_bytes())
    with pytest.raises(ValueError,match="unexpected 2024 cycle list"):
        runner.prepare(tmp_path,("20241017",*DAYS[1:]))
    private = runner.prepare(tmp_path,DAYS)
    for script in ("wrf_archive.py","wrf_update.py","wrf_skin.sh","wrf_portable.py",
                   "wrf_sst_history.py","wrf_gfs.py","wrf_asof.py","wrf_reviewed.py"):
        assert (private/script).read_text("utf8")== (runner.HERE/script).read_text("utf8")
    text = (private/"wrf_d01.sh").read_text("utf8")
    assert text.count(") month=")==len(DAYS)
    assert all(f"{day}) month={day[4:6]}; day=17" in text for day in DAYS)
    assert "2023" not in text and "20241017" not in text
    assert "start_year = 2024" in text and "end_year = 2024" in text
    assert "exit 2" in text
    (private/"wrf_baseline.py").write_text("changed",encoding="utf8")
    with pytest.raises(ValueError,match="changed run material"):
        runner.prepare(tmp_path,DAYS)


def test_unexpected_template_is_not_silently_used():
    with pytest.raises(ValueError, match="unexpected W23 template"):
        runner.dated("wrf_trial.py","_2023.psv",DAYS)


def test_all_published_wrf_rows_and_30_prospective_processes():
    audit.validate(DOC)
    audit.equal_rows(DOC,"changes",figures.comparisons(DOC))
    combined = audit.read(DOC/"prospective.csv")
    assert len(combined)==12 and all(int(r["scored"])==30 for r in combined)
    assert all(int(r["unchanged"])==30 for r in combined
               if r["arm"]=="platform" and r["reference"]=="single")


@pytest.mark.parametrize("change",["adopted","cycle","boundary","forecast","exits","version","default"])
def test_false_completion_or_adoption_is_rejected(change):
    info = audit.load(DOC/"expand_runs.json")[DAYS[0]]
    if change=="adopted":
        info["adopted"] = True
    if change=="cycle":
        info["GFS"][0]["lead_hours"] = 6
    if change=="boundary":
        info["cases"]["fixed"]["wrfbdy_changes"].append("U")
    if change=="forecast":
        info["cases"]["platform"]["vs_single"]["end"]["T2"]["nonzero"] = 1
    if change=="exits":
        info["guests"][0]["guest_exit"] = 1
    if change=="version":
        info["origin"]["server_last_modified"] = "2024-02-01T00:00:00+00:00"
    if change=="default":
        info["default"] = "platform_fusion"
    with pytest.raises(ValueError):
        audit.verify_native(DAYS[0],info,DOC)


@pytest.mark.parametrize("attribute, bad",[
    ("station","USW00003822"), ("offset_minutes","30"), ("distance_km","25"),
    ("obs_C","100"), ("wrf_m_s","120"), ("obs_utc","2023-01-17T03:00:00")])
def test_changed_transfer_rows_raise(attribute,bad):
    day = DAYS[0]
    pairs = [p for p in audit.read(DOC/"extra_pairs.csv") if p["cycle"]==day]
    metrics = [m for m in audit.read(DOC/"extra_metrics.csv") if m["cycle"]==day]
    pairs[0][attribute] = bad
    with pytest.raises(ValueError):
        audit.transfer_scores(day,pairs,metrics)
