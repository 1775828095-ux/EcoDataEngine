"""The tree control changes only the proposer, never the uniform-first gate."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from check_air_transfer import evaluate_arm


def test_tree_control_keeps_a_station_requiring_no_partition(monkeypatch):
    monkeypatch.setenv("ECODATA_PM25_STUDY_POLICY", "stable")
    monkeypatch.setenv("ECODATA_DS_MAX_CALLS", "0")
    base = 7.0 + np.arange(300, dtype=float) % 9
    frame = pd.DataFrame(dict(station="17", grid_time=pd.date_range("2024-01-01", periods=len(base)),
                              observed=base * 1.03, background=base, latitude=35., longitude=-83.,
                              idw=base + 1.0, disagreement=2.))
    frame.attrs["pollutant"] = "PM25"
    _, (result,) = evaluate_arm([frame], "tree", "combined")
    _, (automatic,) = evaluate_arm([frame], "auto", "combined")
    assert result["origin"] == "uniform_first"
    assert result["partition"] == "station_uniform"
    assert not result["grouping_started"]
    assert result["default_rule"] == automatic["default_rule"]
    assert result["product"] == automatic["product"]


@pytest.mark.parametrize("bad", [
    dict(origin="sliceline_discovery"), dict(partition="explicit_tree"),
    dict(grouping_started=True), dict(routing_reason="no_uniform_gain"),
    dict(verdict="DYNAMIC_VALIDATED"), dict(grouping_started=None),
])
def test_reject_mislabelled_partition(bad):
    from check_air_transfer import _check_tree_control
    record = dict(origin="uniform_first", routing_reason="uniform_first",
                  grouping_started=False, partition="station_uniform", verdict="UNIFORM_VALIDATED")
    with pytest.raises(ValueError):
        _check_tree_control({**record, **bad})


def test_tree_control_still_requires_the_local_tree_when_grouping():
    from check_air_transfer import _check_tree_control
    record = dict(grouping_started=True, origin="local_observable_tree", partition="sklearn_honest_tree")
    _check_tree_control(record)
    with pytest.raises(ValueError):
        _check_tree_control({**record, "origin": "repeatable_pm25_split"})
