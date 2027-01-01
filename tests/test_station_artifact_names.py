"""Station products and trials must be findable by the names recorded in a batch download."""
import json
from io import BytesIO

import numpy as np
import pandas as pd
import xarray as xr

from ecodata.desktop import gap_comparison, output_review, selected_processing, station_grid


def test_station_reports_follow_both_prefixes_and_keep_trials_in_netcdf(tmp_path, monkeypatch):
    from ecodata.algorithms import platform_search
    from ecodata.desktop import paired_regimes

    times = pd.date_range("2024-01-01", periods=32, freq="h")
    grid, table = tmp_path / "grid.nc", tmp_path / "obs.csv"
    xr.Dataset({"temperature": (("time", "lat", "lon"), np.full((len(times), 2, 2), 280.), {"units": "K"})},
               coords={"time": times, "lat": [1., 2.], "lon": [3., 4.]}).to_netcdf(grid)
    pd.DataFrame([dict(station=k, time_utc=str(t)+"Z", latitude=1., longitude=3., temperature=282.)
                  for k in ("A", "B", "C") for t in times]).to_csv(table, index=False)
    scan = dict(rows=[dict(name=p.name, format=fmt, bytes=p.stat().st_size, ref=(p, "", None, None), containers=[])
                      for p, fmt in ((grid, "NetCDF"), (table, "CSV"))])
    steps = [[station_grid.EXACT, station_grid.MATCH]]
    task = dict(action="fusion", route="station_grid", table_index=1, grid_index=0, grid_name="temperature",
                table_name="temperature", table_header="temperature", obs_unit="K", unit="K",
                quantity="air_temperature", recipes=steps, recipe_steps=steps,
                mutation_budget=dict(wall_seconds=30, objective_limit=12, proposal_limit=64, total_call_limit=32))

    def write(path, value):
        xr.Dataset(dict(temperature=("time", [value], {"units": "K"}))).to_netcdf(path, engine="h5netcdf")
        return str(path)

    # Isolate export from search while using the desktop's station loader, batch
    # collector, per-task converter, file naming and result cards.
    def search(inputs, request, provider, root, **kwargs):
        key = next(iter(request["station_partitions"]))
        folder = root / "station-1"
        folder.mkdir(parents=True)
        station = dict(station=key, product=write(folder / "background.nc", 280.),
                       delivery_status="BASELINE_RETAINED", status="PASS")
        return dict(stations=[station], status="PASS")

    def evaluate(frame, station, request, folder, **kwargs):
        review = dict(verdict="UNIFORM_VALIDATED", three_way_confirmation={"frozen": True},
                      confirmation_metrics=dict(RMSE=1., MAE=1., count=1),
                      reference_basis="held_out_station_measurements")
        if station["station"] == "B":
            review.update(candidate_graph_key="IDW", candidate_steps=["spatial.idw"],
                          deployed_candidate_counts={"IDW": 1})
            return review, write(folder / "regime_product.nc", 281.)
        write(folder / "regime_trial.nc", 284.)
        return dict(review, group_delivery_status="TRIAL_AVAILABLE", trial_artifact="regime_trial.nc"), None

    monkeypatch.setattr(selected_processing, "assert_current", lambda *args, **kw: None)
    monkeypatch.setattr(platform_search, "submit_search", search)
    monkeypatch.setattr(paired_regimes, "evaluate", evaluate)
    result = selected_processing._run(scan, [("C1:fusion", dict(task, target_format="HDF5-NetCDF")),
                                            ("C2:fusion", task)], tmp_path/"run", model_id="data_only")
    assert not result["failed_tasks"]
    files = dict(result["files"])
    assert len(files) == len(result["files"])
    assert result["dynamic_regime_report"]["trial_artifact"] == "group-1-station-1-group-trial.nc"
    cards = output_review.cards(result, dict(source_formats=["NetCDF", "CSV"], target_format=result["target_format"]))
    for index, ext in enumerate(("h5", "nc"), 1):
        rows = result["original_report"][index-1]["report"]
        stations = {s["station"]: s for item in rows if (s := item.get("mutation_search"))}
        assert set(stations) == {"A", "B", "C"}
        for number, key in enumerate(("A", "B", "C"), 1):
            prefix = f"group-{index}-" + (f"search-{number}-" if number > 1 else "")
            summary, = json.loads(files[prefix+"paired-mutation-summary.json"])["stations"]
            station = stations[key]
            assert summary["product"] == station["product"] and station["station"] == summary["station"]
            primary = prefix + "station-1-product." + ext
            with xr.open_dataset(BytesIO(files[primary]), engine="h5netcdf") as ds:
                assert ds.temperature.item() == (281. if key == "B" else 280.)
            if key == "B":
                assert summary["group_delivery"]["default_file"] == station["group_delivery"]["default_file"] == primary
                assert any("默认文件 " + primary in row.get("audit", []) for row in cards)
            else:
                trial = prefix + "station-1-group-trial.nc"
                assert summary["group_trial_artifact"] == station["group_trial_artifact"] == trial
                assert json.loads(files[prefix+"station-1-group-review.json"])["trial_artifact"] == trial
                with xr.open_dataset(BytesIO(files[trial]), engine="h5netcdf") as ds:
                    assert ds.temperature.item() == 284.


def test_station_rename_is_copy_only_and_does_not_rewrite_frozen_evidence():
    station = dict(group_delivery=dict(default_file="station-1-product.nc"), product="original/path.nc")
    entry, = gap_comparison.rename_default_file([dict(mutation_search=station)], lambda name: "group-2-" + name)
    assert entry["mutation_search"]["product"] == station["product"]
    assert entry["mutation_search"]["group_delivery"]["default_file"] == "group-2-station-1-product.nc"
    assert station["group_delivery"]["default_file"] == "station-1-product.nc"
    evidence = b'{"trial_artifact":"station-1-product.nc", "source":"station-1-product.nc"}'
    files = [("station-1-product.nc", b"data"), ("station-1-selection_freeze.json", evidence)]
    assert dict(gap_comparison.prefix_delivery_files(files, "group-2-"))["group-2-station-1-selection_freeze.json"] == evidence
