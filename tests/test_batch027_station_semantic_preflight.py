"""The exact desktop handoff prevents huge temporal overlap allocations."""
from contextlib import ExitStack

import pandas as pd
import pytest

from ecodata.algorithms.plugins import TemporalSemanticPlugin
from ecodata.desktop.workflow_inputs import bind_workflow_inputs
import test_batch027_station_semantic_day as fixture


def test_native_half_day_clock_is_bounded_before_starting_A(tmp_path, monkeypatch):
    path = tmp_path / "six-year-source"
    # The source is only a small 7x7 grid: a raw cell-count cap does not
    # detect the much larger native time x time overlap matrix.
    native = fixture.native
    def enlarged(dates, *, role=None):
        return native(dates if role else pd.date_range(dates[0], periods=1537, freq="D"), role=role)
    monkeypatch.setattr(fixture, "native", enlarged)
    scan, row, _, _ = fixture.option(path)
    def forbidden(*args, **kwargs):
        raise AssertionError("A ran before preflight rejected an over-budget native time axis")
    monkeypatch.setattr(TemporalSemanticPlugin, "run", forbidden)
    with pytest.raises(ValueError, match="budget was exceeded before replay"), ExitStack() as stack:
        bind_workflow_inputs(scan, row["field_bindings"], row["graph"], stack, full=True,
             resources=row.get("resource_bindings"), variable=fixture.V, task_id=row["task"])
