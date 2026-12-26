"""Formal RMSE checks on grid adapters must preserve the paired review and proxy labels."""
from contextlib import ExitStack
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.desktop import indexed_table_recipe, paired_risk, sampled_grid, station_grid
from ecodata.desktop.windowed_grid_recipe import Resampling, source


@pytest.mark.parametrize("bias,spike", [(False, False), (True, False), (True, True)])
def test_station_group_comparison(monkeypatch, bias, spike):
    # Hold out whole stations, then fit each offset on the first four days only.
    # One of 24 groups can deteriorate badly even if the previous count passes.
    dates = pd.date_range("2024-01-01", periods=8)
    keys = set(range(24))

    def read(station):
        return [(station, t, 10., 9. if spike and station == 0 and i >= 4 else 11.)
                for i, t in enumerate(dates)]

    table = SimpleNamespace(held=keys, read=read, category="station",
                            header=["station", "grid_time", "background", "observed"])
    monkeypatch.setattr(indexed_table_recipe, "table", lambda *args: table)
    monkeypatch.setattr(station_grid, "load",
                        lambda *a, table_data, **kw: {station_grid.EXACT: table_data})
    report = station_grid.review(
        {"rows": [{"format": "CSV"}]},
        {"table_index": 0, "table_field": {"name": "temp"}, "obs_unit": "K"},
        [station_grid.EXACT] + ([station_grid.BIAS] if bias else []),
    )
    review = report["acceptance_sampling"]
    if not bias:
        # A background self-comparison carries no independent gain evidence.
        assert review.get("acceptance_rule") != paired_risk.RULE
        assert all(row["reference"] == "heldout_station_observations_comparison_only"
                   for row in report["sampled_scores"])
        return
    assert review["acceptance_rule"] == paired_risk.RULE
    assert review["posterior_diagnostic_only"] and review["population"] == 24
    assert review["unit"] == "withheld_station"
    assert report["count"] == 24 * 4
    if spike:
        assert review["posterior_probability"] == 1
        assert report["status"] == "failed"
        assert not review["risk"]["peak_ok"]
    else:
        assert report["status"] == "checked"
        assert review["risk"]["mean_paired_gain"] == 1


def test_sealed_grid_tiles_stay_reconstruction_only(tmp_path, monkeypatch):
    dates = pd.date_range("2022-01-01", periods=40)
    pairs = [(i, i) for i in range(len(dates))]
    seed = 123
    rows = []
    for i, amplitude in enumerate((1, 4)):
        path = tmp_path / f"input-{i}.nc"
        wave = np.repeat([1., -1.] * 8, 2)
        data = np.broadcast_to(10 + amplitude * wave, (40, 32, 32)).astype("float32")
        attrs = dict(units="mm", physical_variable="precipitation_amount", physical_definition="test",
                     spatial_semantics="grid_estimate", temporal_semantics="instantaneous")
        ds = xr.Dataset({"p": (("time", "lat", "lon"), data, attrs)},
                        coords=dict(time=dates, lat=np.arange(32), lon=np.arange(32)),
                        attrs=dict(crs="EPSG:4326", source_id=f"source{i}"))
        ds.to_netcdf(path)
        rows.append(dict(ref=(path, None, None, None), bytes=path.stat().st_size, format="NetCDF"))
    monkeypatch.setattr(sampled_grid.psutil, "virtual_memory", lambda: SimpleNamespace(available=16*2**20))
    seal = list(map(str, dates[36:]))
    task = dict(fields=[(0, "p"), (1, "p")], quantity="precipitation_amount", unit="mm",
                locked_holdout=dict(window=[0, 0, 32, 32], times=pairs[32:]),
                recipe_review_units=dict(times=pairs[32:36]), window_trial_seed=seed,
                mutation_confirmation_times=seal,
                mutation_reservation=dict(status="RESERVED", frozen_before_recommendation_review=True,
                                          confirmation_times=seal,
                                          recommendation_review_times=list(map(str, dates[32:36]))))
    with ExitStack() as stack:
        a, b = [source(stack, row, dict(name="p"), "mm") for row in rows]
        a.source_index, b.source_index = 0, 1
        result = sampled_grid.try_stream(stack, dict(rows=rows), "test", task, tmp_path,
                                         None, a, b, a.whole, pairs, Resampling.bilinear, None)
    details = json.loads(dict(result["files"])["confirmation.json"])
    assert details["independent_days"] and details["confirmation_days"] == 4
    accuracy = details["accuracy"]
    assert accuracy["status"] == "pending"
    assert accuracy["basis"] == "external_accuracy_reference_required"
    audit = accuracy["diagnostic_sampling"]
    assert audit["acceptance_rule"] == paired_risk.RULE
    assert audit["sampling_seed"] == seed and audit["population"] == 4
    assert audit["unit"] == "withheld_time_and_spatial_block"
    assert audit["posterior_diagnostic_only"] and audit["status"] == "checked"
    assert not details["report"]["accuracy_established"]


@pytest.mark.parametrize("timed", [False, True])
def test_formal_window_review_keeps_spatial_unit_and_proxy_label(tmp_path, timed):
    from ecodata.desktop import recipe_trials, windowed_grid_recipe

    fields = [dict(name="temperature", unit="degC") for _ in range(2)]
    rows = []
    coords = dict(lat=8 - (np.arange(80) + .5) * .1, lon=(np.arange(64) + .5) * .1)
    dims = ("lat", "lon")
    if timed:
        coords["time"] = pd.date_range("2023-01-01", periods=12)
        dims = ("time", *dims)
    for i, field in enumerate(fields):
        path = tmp_path / f"temp-{i}.nc"
        data = np.full(tuple(len(coords[d]) for d in dims), 10.)
        attrs = dict(units="degC", temporal_semantics="instantaneous" if timed else "static")
        ds = xr.Dataset({"temperature": (dims, data, attrs)},
                        coords=coords, attrs={"crs": "EPSG:4326"})
        ds.to_netcdf(path, engine="scipy")
        rows.append(dict(name=path.name, ref=(path, "", None, None), format="NetCDF",
                         fields=[field], bytes=path.stat().st_size))
    steps = ["units.harmonize", "format.normalize", "raster_task.spatial.bilinear",
             recipe_trials.FILL, recipe_trials.BLEND]
    task = dict(route="windowed_grid_recipe", action="fusion", quantity="air_temperature",
                unit="degC", field_metadata=fields, window_trial_seed=4,
                fields=[(i, f["name"]) for i, f in enumerate(fields)], recipes=[steps])
    report = windowed_grid_recipe.review(dict(rows=rows), task, steps)
    audit = report["acceptance_sampling"]
    assert audit["unit"] == ("withheld_time_and_spatial_block" if timed else "withheld_spatial_block")
    assert audit["acceptance_rule"] == paired_risk.RULE
    assert audit["posterior_diagnostic_only"] and audit["sampling_seed"] == 4
    assert audit["status"] == "checked" and audit["risk"]["mean_paired_gain"] == 0
    assert recipe_trials.require_external_reference(report)["status"] == "pending"
