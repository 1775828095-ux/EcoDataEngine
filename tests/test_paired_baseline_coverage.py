import json

import numpy as np
import pandas as pd
import pytest

from ecodata.algorithms.platform_search import SearchInput, submit_search


def paired(station, residual, n=24):
    background = np.arange(n, dtype=float)
    return pd.DataFrame(dict(station=station, grid_time=pd.date_range("2020-01-01", periods=n, freq="D"),
                             observed=background + residual, background=background,
                             longitude=118., latitude=31., unit="mm"))


def run_paired(frame, folder, budget):
    inputs = [SearchInput("pairs.csv", "paired_observations", frame.to_csv(index=False).encode())]
    request = dict(task="temporal", adapter="paired_station_calibration", variable="precipitation", unit="mm")
    return submit_search(inputs, request, None, folder, budget=budget, seed=11)


def test_no_search_budget_scores_every_eligible_station(tmp_path):
    stations = [paired(f"S{i}", i) for i in range(9)]
    frame = pd.concat([*stations, paired("short", 2., 6)], ignore_index=True)
    budget = dict(objective_limit=0, total_call_limit=0, proposal_limit=0, wall_seconds=0)
    def check(data, folder):
        result = run_paired(data, folder, budget)
        saved = json.loads((folder / "paired_summary.json").read_text(encoding="utf8"))
        assert saved["baseline_coverage"] == result["baseline_coverage"]
        assert {key: saved["baseline_coverage"][key] for key in ("stations", "scored", "unscorable")} == {
            "stations": 10, "scored": 9, "unscorable": 1}
        rows = {row["station"]: row for row in saved["stations"]}
        assert set(rows) == set(frame.station)
        for i in range(9):
            row = rows[f"S{i}"]
            assert row["baseline_score_status"] == "SCORED"
            assert row["status"] == "BUDGET_STOP"
            assert not row.get("product") and not row.get("best")
            assert row.get("mutation_actual_new_executions", 0) == 0
            score = row["baseline_selection"]
            assert score["RMSE"] == pytest.approx(i)
            assert score["MAE"] == pytest.approx(i)
            assert score["denominator"] == 6
        assert rows["short"]["baseline_score_status"] == "UNSCORABLE"
        assert rows["short"]["baseline_score_reason"]
        assert not rows["short"].get("baseline_selection")
        return rows

    original = check(frame, tmp_path / "original")
    changed = frame.copy()
    changed.loc[changed.grid_time >= pd.Timestamp("2020-01-19"), "observed"] += 500.
    modified = check(changed, tmp_path / "altered_confirmation")
    for i in range(9):
        assert modified[f"S{i}"]["baseline_selection"] == original[f"S{i}"]["baseline_selection"]


def test_search_error_keeps_already_scored_baseline(tmp_path, monkeypatch):
    from ecodata.algorithms import platform_search

    # Inject a station-search failure after the real public adapter accepts its
    # inputs. The mandatory background evaluation still uses the real validator.
    submit = platform_search.submit_search
    def fail_station_search(inputs, request, *args, **kwargs):
        if request.get("adapter") != "paired_station_calibration":
            raise RuntimeError("station backend unavailable")
        return submit(inputs, request, *args, **kwargs)
    monkeypatch.setattr(platform_search, "submit_search", fail_station_search)

    budget = dict(objective_limit=20, total_call_limit=30, proposal_limit=32, wall_seconds=30)
    result = run_paired(paired("A", 2), tmp_path / "failed_search", budget)
    row, = result["stations"]
    assert row["baseline_score_status"] == "SCORED"
    assert row["baseline_selection"]["RMSE"] == pytest.approx(2.)
    assert row["baseline_selection"]["denominator"] == 6
    assert "station backend unavailable" in row["error"]
    assert row["delivery_status"] == "BASELINE_RETAINED"
    assert not row.get("best")
    assert "fail_station_search" in row["enhancement_failure"]["traceback"]
    import xarray as xr

    with xr.open_dataset(row["product"]) as output:
        assert output.attrs["enhancement_recommended"] == "false"
        np.testing.assert_array_equal(output.time, pd.date_range("2020-01-13", periods=12))
        np.testing.assert_array_equal(output.precipitation.values.ravel(), np.arange(12, 24.))
