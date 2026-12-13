"""The current-input toolkit accepts the same paired station series as the desktop."""
import json

import pandas as pd
import pytest

from ecodata.algorithms import platform_search
from ecodata.algorithms.paired_budget import paired_search_budget


@pytest.mark.parametrize("semantic_type", [None, "continuous"])
def test_current_input_routes_paired_data_once_and_preserves_search_budget(tmp_path, monkeypatch, semantic_type):
    times = pd.date_range("2001-01-01", periods=24, freq="h")
    rows = [(station, t, i, i + offset, 32., 111., "K")
            for station, offset in (("A", 1), ("B", 2), ("C", 3))
            for i, t in enumerate(times)]
    frame = pd.DataFrame(rows, columns=["station", "grid_time", "observed", "background",
                                        "latitude", "longitude", "unit"])
    data = platform_search.SearchInput("matches.csv", "paired_observations", frame.to_csv(index=False).encode())
    request = dict(adapter="paired_station_calibration", task="temporal", variable="temperature", unit="K")
    if semantic_type is not None:
        request["semantic_type"] = semantic_type
    original = platform_search.parse_inputs
    parsed_roles = []

    def track_inputs(items):
        parsed_roles.append([item.role for item in items])
        return original(items)

    monkeypatch.setattr(platform_search, "parse_inputs", track_inputs)
    folder = tmp_path / "paired"
    checkpoint = folder / "station_baselines.json"
    snapshots = []

    def progress(message):
        if checkpoint.exists() and not snapshots:
            assert not (folder / "paired_summary.json").exists()
            snapshots.append(json.loads(checkpoint.read_text(encoding="utf-8")))

    result = platform_search.process_current_input([data], request, folder, budget={"wall_seconds": 0}, progress=progress)

    assert parsed_roles == [["paired_observations"]]
    assert result["budget"] == paired_search_budget(3, len(frame), {"wall_seconds": 0})
    assert result["baseline_coverage"] == {"stations": 3, "scored": 3, "unscorable": 0}
    assert result["station_baselines"] == str(checkpoint)
    assert len(snapshots) == 1 and snapshots[0]["baseline_coverage"] == result["baseline_coverage"]
    assert [s["baseline_selection"] for s in snapshots[0]["stations"]] == [
        s["baseline_selection"] for s in result["stations"]]
    assert all("status" not in s for s in snapshots[0]["stations"])
    assert {s["station"]: s["baseline_selection"]["RMSE"] for s in result["stations"]} == {"A": 1, "B": 2, "C": 3}
    assert not result["recommendation_review"]["recommended"]
    assert all(not row.get("product") for row in result["stations"])
    on_disk = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    assert on_disk["baseline_coverage"] == result["baseline_coverage"]
    assert on_disk["test_used_for_selection"] is False
    assert on_disk["post_selection_stability"]["used_for_selection"] is False


def test_time_parse_failure_is_scoped_to_its_station(tmp_path):
    dates = pd.date_range("2001-01-01", periods=12, freq="D")
    records = []
    for station, timestamps in (("A", [*dates[:-1].astype(str), "invalid"]), ("B", dates.astype(str))):
        for index, stamp in enumerate(timestamps):
            records.append((station, stamp, index, index + 1, 32., 111., "K"))
    frame = pd.DataFrame(records, columns=["station", "grid_time", "observed", "background",
                                          "latitude", "longitude", "unit"])
    data = platform_search.SearchInput("matches.csv", "paired_observations", frame.to_csv(index=False).encode())
    result = platform_search.process_current_input([data], dict(adapter="paired_station_calibration",
        task="temporal", variable="temperature", unit="K"), tmp_path / "dates", budget={"wall_seconds": 0})
    failed, scored = result["stations"]
    assert failed["station"] == "A" and failed["baseline_score_status"] == "UNSCORABLE"
    assert failed["baseline_score_reason"] and "baseline_selection" not in failed
    assert scored["station"] == "B" and scored["baseline_selection"]["RMSE"] == 1
