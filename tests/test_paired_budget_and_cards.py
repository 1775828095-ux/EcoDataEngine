import pytest

from ecodata.algorithms.paired_budget import DEFAULT_BUDGET, paired_search_budget, station_search_slots
from ecodata.desktop.output_review import cards


def test_paired_search_budget_scales_and_preserves_explicit_limits():
    assert paired_search_budget(1, 24) == DEFAULT_BUDGET
    assert paired_search_budget(6, 600)["wall_seconds"] == 90
    assert paired_search_budget(1, 50_000)["wall_seconds"] == 150
    bulk = paired_search_budget(25_000, 121_000_000)
    assert bulk["wall_seconds"] == 480
    assert paired_search_budget(100, 9_000, {"wall_seconds": 5})["wall_seconds"] == 5
    assert station_search_slots(6, paired_search_budget(6, 600)) == tuple(range(6))
    for limit in DEFAULT_BUDGET:
        assert not station_search_slots(25_000, dict(bulk, **{limit: 0}))
    slots = station_search_slots(25_000, bulk)
    assert (slots[0], slots[-1]) == (0, 24_999)
    assert len(set(slots)) == len(slots) <= bulk["proposal_limit"] // 4
    with pytest.raises(ValueError):
        paired_search_budget(1, 24, {"wall_seconds": float("nan")})


def test_budget_stop_displays_measured_background_and_coverage_without_a_product():
    score = dict(RMSE=2.5, MAE=2., denominator=12)
    mutation = dict(station="A", status="BUDGET_STOP", baseline_score_status="SCORED", baseline_selection=score)
    coverage = dict(total=2, scored=1, unscored=1, products=0, score_file="station-baseline-scores.csv")
    for backend in ("station_grid", "indexed_table_recipe"):
        reports = [dict(station_score_coverage=coverage), dict(mutation_search=mutation, methods=[])]
        result = dict(mode="selected_operations", original_report=[dict(task="T", backend=backend, report=reports)])
        rows = cards(result, dict(source_formats=["CSV"], target_format="CSV", conversion_reason="test"))
        assert "1 个未能评分" in rows[0]["reason"]
        assert not any(row["selected"] for row in rows)
        assert [row["metrics"] for row in rows if row["metrics"]] == [dict(score, count=12)]


def test_station_score_evidence_keeps_its_csv_format_when_products_are_converted():
    from ecodata.desktop.format_export import convert_result_outputs

    score_file = ("station-baseline-scores.csv", b"station,RMSE\n0017,1.25\n")
    result = dict(target_format="CSV", files=[score_file], local=dict(artifacts=[]))
    converted = convert_result_outputs(result, "Parquet")
    assert converted["files"] == [score_file]
    assert converted["local"]["artifacts"] == []


def test_desktop_work_directory_follows_launcher_scratch_location(tmp_path, monkeypatch):
    from pathlib import Path
    from ecodata.core.temporary import TemporaryDirectory

    root = tmp_path / "temporary-v1"
    monkeypatch.setenv("ECODATA_SCRATCH_ROOT", str(root))
    with TemporaryDirectory(prefix="ecodata-desktop-") as run:
        assert Path(run).parent == root
