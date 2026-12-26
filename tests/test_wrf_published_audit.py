"""Published W23 arithmetic, station coverage and snapshot versus final gates."""
import json

import pytest

from tools.downstream import wrf_published_audit as audit


def test_all_published_scores_and_site_coverage_can_be_recomputed():
    coverage, changes = [], []
    results = list(audit.audit(audit.FOLDER, final=True, coverage=coverage, changes=changes))
    assert len(results) == 24
    assert len(coverage) == len(changes) == 30
    assert sum(r["role"] == "new_weather_process" for r in changes) == 27
    assert sum(r["complete_six"] for r in coverage) == 30
    assert sum(r["passed"] for r in coverage) == 180
    assert all(item["passed"] + len(list(filter(None,item["missing"].split("|")))) == 6 for item in coverage)
    for item in results:
        assert item["scored"] + item["missing"] == sum(c["role"] == item["role"] for c in coverage)


def test_snapshot_is_not_completion():
    days = audit.plan.eligible()[:24]
    audit.check_plan(days, True)
    audit.check_plan(days[:3], False)
    for invalid in (days[:3], days[::-1], days[1:], days+(days[-1],)):
        with pytest.raises(ValueError):
            audit.check_plan(invalid, True)


@pytest.mark.parametrize("kind", ["name", "count", "time", "distance", "score", "solver", "buoy"])
def test_invalid_evidence_rejected(kind):
    folder = audit.FOLDER
    runs = json.loads((folder/"expand_runs.json").read_text(encoding="utf8"))
    day = next(iter(runs))
    info = runs[day]
    pairs, water, metrics = [[r for r in audit.read(folder,"expand",key) if r["cycle"] == day]
                             for key in ("pairs","sst_pairs","metrics")]
    p = next(p for p in pairs if p["qc"] == "passed")
    m = next(r for r in metrics if r["qc"] == "passed")
    if kind == "name":
        p["station"] = "unknown"
    elif kind == "count":
        m["unpaired"] = "5"
    elif kind == "time":
        p["offset_minutes"] = "11"
    elif kind == "distance":
        p["distance_km"] = "24.1"
    elif kind == "score":
        m["rmse_C"] = "0"
    elif kind == "solver":
        info["cases"]["trial"]["real_wrf_exits"][1] = "wrf.exe 1"
    elif kind == "buoy":
        water[0]["offset_seconds"] = "660"
    with pytest.raises(ValueError):
        audit.validate_cycle(day, info, pairs, water, metrics)
