"""The dynamic grouping switch is independent of online access."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr


@pytest.mark.parametrize("api_key,mock,expected", [(None, False, None), ("mock-key", True, None),
                                                 ("test-key", False, "test-key")])
def test_processing_switch_is_per_task_and_distinct_from_offline(tmp_path, monkeypatch, api_key, mock, expected):
    from ecodata.desktop import selected_processing, station_grid, indexed_table_recipe, windowed_grid_recipe

    calls = {}
    def capture(scan, tid, task, *args, regime_key=None):
        calls[tid] = regime_key
        return dict(files=[("input.nc", b"ok")], source_formats=["NetCDF"], target_format="NetCDF",
                    original_report={}, local=dict(artifacts=[], reason="verified input"))

    monkeypatch.setattr(selected_processing, "assert_current", lambda *a, **k: None)
    tasks, wanted = [], {}
    for backend in (station_grid, indexed_table_recipe, windowed_grid_recipe):
        monkeypatch.setattr(backend, "run", capture)
        route = backend.__name__.split(".")[-1]
        for enabled in (False, True, None):
            task = dict(route=route, fields=[], recipes=[])
            if enabled is not None:
                task["enable_dynamic_regime"] = enabled
            key = f"{route}-{enabled}"
            tasks.append((key, task))
            wanted[key] = False if enabled is False else expected
    result = selected_processing._run({}, tasks, tmp_path, api_key=api_key, mock=mock)
    assert not result["failed_tasks"]
    assert calls == wanted


def test_indexed_pair_forwards_explicit_opt_out(tmp_path, monkeypatch):
    from ecodata.desktop import indexed_table_recipe as table, local_search

    idx = pd.MultiIndex.from_product([["s"], pd.date_range("2020", periods=3)],
                                     names=["station_id", "time"])
    source = SimpleNamespace(groups=["period"])
    monkeypatch.setattr(table, "pair", lambda *a: (source, source))
    monkeypatch.setattr(table, "rows_for", lambda *a: pd.Series([1., 2., 3.], index=idx))
    monkeypatch.setattr(local_search, "run_paired", lambda *a, **kw: kw.get("regime_key"))
    task = dict(quantity="temperature", unit="K", fields=[(0, "t"), (1, "t")])
    assert table.run_search({}, "t", task, tmp_path, None, regime_key=False) is False
    assert table.run_search({}, "t", task, tmp_path, None) is None


@pytest.mark.parametrize("enabled,key,expected", [(True, None, [None]), (False, "test-key", []),
                                                 (True, False, [])])
def test_station_keeps_the_uniform_product_even_without_grouping(tmp_path, monkeypatch, enabled, key, expected):
    from ecodata.algorithms import platform_search
    from ecodata.desktop import local_search, paired_regimes

    values = np.arange(8.)
    product = tmp_path / "validated.nc"
    xr.Dataset({"temperature": ("time", values)}).to_netcdf(product, engine="h5netcdf")
    station = dict(station="s", product=str(product))
    frame = pd.DataFrame(dict(station="s", observed=values, background=values + .1))
    scan = dict(rows=[dict(name=n, format="NetCDF") for n in ("a", "b")])
    calls = []
    def evaluate(*args, api_key, **kw):
        calls.append(api_key)
        return dict(verdict="PRUNED_TO_GLOBAL"), None

    monkeypatch.setattr(platform_search, "submit_search", lambda *a, **kw: dict(stations=[station], status="PASS"))
    monkeypatch.setattr(paired_regimes, "evaluate", evaluate)
    result = local_search.run_paired(
        scan, "t", dict(recipes=[[]], unit="K", enable_dynamic_regime=enabled),
        frame, dict(variable="temperature"), tmp_path, None, [], source_indices=(0, 1),
        include_native=False, persist_scores=False, regime_key=key)
    assert calls == expected
    files = dict(result["files"])
    assert ("station-1-group-review.json" in files) == bool(expected)
    assert files["station-1-product.nc"] == product.read_bytes()
