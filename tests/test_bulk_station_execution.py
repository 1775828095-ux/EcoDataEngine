"""Ensure the selected local fusion route scores full station IDs across file blocks."""
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr


def station_task(tmp_path, fmt, periods=12):
    from ecodata.desktop.station_grid import EXACT, MATCH
    times = pd.date_range("2024-01-01", periods=periods, freq="h")
    path = tmp_path / "grid.nc"
    xr.Dataset({"temperature": (("time", "lat", "lon"), np.arange(4.*periods).reshape(periods, 2, 2),
                                {"units": "K"})}, coords={"time": times, "lat": [1., 2.], "lon": [3., 4.]}).to_netcdf(path)
    parts = []
    for t, time in enumerate(times):
        for num, station in enumerate(("001", "1", "B", "C", "D", "E", "F", "G", "outside", "short", "offtime")):
            if station == "short" and t >= 4:
                continue
            parts.append(dict(station=station, time_utc=str(time + pd.Timedelta(days=2) if station=="offtime" else time)+"Z", longitude=8. if station=="outside" else 3.,
                              latitude=1., temperature=4.*t+num))
    parts += [parts[0].copy(), dict(parts[0], station=""), dict(next(row for row in parts if row["station"]=="G"), temperature=12345.)]
    table = pd.DataFrame(parts)
    data = tmp_path / ("stations.parquet" if fmt == "Parquet" else "stations.csv")
    if fmt == "Parquet":
        table.to_parquet(data, row_group_size=9, index=False)
    else:
        table.to_csv(data, index=False)
    def source(p, f):
        return dict(name=p.name, format=f, bytes=p.stat().st_size, ref=(p, "", None, None), containers=[])
    scan = {"rows": [source(path, "NetCDF"), source(data, fmt)]}
    task = dict(action="fusion", route="station_grid", table_index=1, grid_index=0, grid_name="temperature",
                table_name="temperature", table_header="temperature", obs_unit="K", unit="K", quantity="air_temperature",
                recipes=[[EXACT, MATCH]], recipe_steps=[[EXACT, MATCH]], mutation_budget={"wall_seconds": 0})
    return scan, task


def test_single_point_requires_declared_support_and_identical_coordinates(tmp_path):
    from ecodata.desktop import station_grid as sg
    scan, task = station_task(tmp_path, "CSV")
    path = tmp_path / "grid.nc"
    with xr.open_dataset(path) as source:
        point = source.isel(lat=[0], lon=[0]).load()
    point.to_netcdf(path)
    with pytest.raises(ValueError, match="网格缺少有效地理覆盖"):
        sg.load(scan, task)
    point.temperature.attrs["spatial_semantics"] = "point"
    point.to_netcdf(path)
    frame = sg.load(scan, task)[sg.EXACT]
    assert len(frame) and (frame.longitude == 3.).all() and (frame.latitude == 1.).all()
    point.assign_coords(lon=[3.000001]).to_netcdf(path)
    with pytest.raises(sg.NoStationMatches, match="覆盖之外"):
        sg.load(scan, task)


@pytest.mark.parametrize("fmt", ["CSV", "Parquet"])
def test_all_identifiable_stations_including_cross_group_duplicates(tmp_path, monkeypatch, fmt):
    from ecodata.desktop import station_bulk, station_grid
    monkeypatch.setattr(station_bulk, "BATCH_ROWS", 13)
    scan, task = station_task(tmp_path, fmt)
    result = station_grid.run(scan, "fusion", task, tmp_path/"run", None, None)
    summary = result["station_score_coverage"]
    assert (summary["total"], summary["scored"], summary["unscored"], summary["products"]) == (11, 8, 3, 0)
    assert summary["unidentified_rows"] == 1
    assert result["score_only"] and not result["local"]["artifacts"]
    frame = pd.read_csv(BytesIO(dict(result["files"])[summary["score_file"]]), dtype={"station": str}).set_index("station")
    assert frame.index.is_unique and frame.index.size == 11
    assert frame.loc["001", "RMSE"] == 0. and frame.loc["1", "RMSE"] == 1.
    assert frame.loc["G", "RMSE"] == 7. and frame.loc["G", "paired_records"] == 11
    for key in ("G", "001"):
        assert frame.loc[key, "denominator"] == frame.loc[key, "selection_count"]
        assert frame.loc[key, "acceptance_status"] == "TRIAL_ONLY"
        assert "确认期" in frame.loc[key, "acceptance_reason"]
    assert "覆盖之外" in frame.loc["outside", "baseline_score_reason"]
    assert frame.loc["outside", "selection_shortfalls"] == "[2, 2, 2]"
    assert frame.loc["offtime", "confirmation_shortfalls"] == "[2, 2, 2]"
    assert frame.loc["short", "paired_records"] == 4
    assert "nine" in frame.loc["short", "baseline_score_reason"]
    assert "时间" in frame.loc["offtime", "baseline_score_reason"]
    assert frame.loc["C", "search_status"] == "BUDGET_STOP"
    assert (tmp_path/"run"/summary["score_file"]).read_bytes() == dict(result["files"])[summary["score_file"]]
    assert not list((tmp_path/"run").glob("station-pairing-*"))


def test_failed_optional_search_keeps_prior_score(tmp_path, monkeypatch):
    from ecodata.desktop import local_search, station_grid
    scan, task = station_task(tmp_path, "Parquet")
    task["mutation_budget"] = dict(wall_seconds=5, proposal_limit=4, objective_limit=1, total_call_limit=1)
    def fail(*args, **kwargs):
        raise ValueError("independent validation could not run")
    monkeypatch.setattr(local_search, "run_paired", fail)
    result = station_grid.run(scan, "fusion", task, tmp_path/"run", None, None)
    summary = result["station_score_coverage"]
    frame = pd.read_csv(BytesIO(dict(result["files"])[summary["score_file"]]))
    failed = frame[frame.search_status == "SEARCH_ERROR"]
    assert len(failed) == 1 and failed.RMSE.notna().all()
    assert "validation" in failed.search_reason.iloc[0]
    assert (summary["scored"], summary["products"]) == (8, 0)


def test_score_only_archive_preserves_csv_without_completing_fusion(tmp_path, monkeypatch):
    from ecodata.desktop import selected_processing, station_bulk
    monkeypatch.setattr(station_bulk, "BATCH_ROWS", 13)
    monkeypatch.setattr(selected_processing, "assert_current", lambda *args, **kwargs: None)
    scan, task = station_task(tmp_path, "Parquet")
    task["target_format"] = "NetCDF"
    result = selected_processing._run(scan, [("fusion", task)], tmp_path/"run", mock=True)
    assert not result["processing_completed"] and result["continuation"]["status"] == "BLOCKED"
    assert not result["local"]["artifacts"] and result["failed_tasks"][0]["stage"] == "station_products"
    assert "group-1-station-baseline-scores.csv" in dict(result["files"])
    report = result["original_report"][0]["report"][-1]["station_score_coverage"]
    assert report["total"] == 11
    assert report["score_file"] in dict(result["files"]) and result["target_format"] == "CSV"



def test_volume_execution_skips_native_writeback_for_data_only(tmp_path, monkeypatch):
    from ecodata.desktop import local_search, station_grid
    scan, task = station_task(tmp_path, "Parquet")
    task["mutation_budget"] = dict(wall_seconds=10, proposal_limit=8, objective_limit=2, total_call_limit=2)
    seen = []
    def inspect(*args, **kwargs):
        seen.append(kwargs["include_native"])
        raise ValueError("checked native eligibility")
    monkeypatch.setattr(local_search, "run_paired", inspect)
    result = station_grid.run(scan, "fusion", task, tmp_path/"run", "data_only", None)
    assert seen == [False, False] and result["station_score_coverage"]["scored"] == 8


def test_candidate_csv_uses_measured_selection_metrics():
    from ecodata.desktop.station_bulk import score_row
    status = dict(station="a", baseline_score_status="SCORED",
                  baseline_selection=dict(RMSE=4, MAE=3, denominator=9),
                  best=dict(key="f", status="ELIGIBLE_OUTPUT",
                            metrics=dict(RMSE=2, MAE=1.5, denominator=9, objective=1.7,
                                         objective_basis="Equal-block mean RMSE")))
    row = score_row(status)
    assert (row["RMSE"], row["candidate_RMSE"], row["candidate_denominator"], row["candidate_objective"]) == (4, 2, 9, 1.7)
    assert row["candidate_status"] == "ELIGIBLE_OUTPUT" and row["candidate_key"] == "f"
    assert score_row({"station":"a"})["candidate_RMSE"] is None


def test_station_preflight_pairs_per_station_before_reading_scores(tmp_path, monkeypatch):
    from ecodata.desktop import local_search, station_bulk, station_grid as sg
    scan, task = station_task(tmp_path, "CSV", periods=32)
    actual = pd.read_csv(tmp_path / "stations.csv", dtype={'station': str})
    times = pd.to_datetime(actual.time_utc)
    shift = actual.station.eq('1') & times.dt.hour.mod(4).ne(0)
    actual.loc[shift, 'time_utc'] = (times[shift] - pd.Timedelta(minutes=7)).astype(str)
    actual.to_csv(tmp_path / 'stations.csv', index=False)
    task['recipe_steps'].append([sg.NEAREST, sg.MATCH])
    task['station_graph_time_matching'] = [sg.EXACT]
    rows = sg.load(scan, task, table_data=actual)
    plans = station_bulk.plan_station_matches(rows, [sg.EXACT, sg.NEAREST], task)
    assert plans['001']['method'] == sg.EXACT and plans['1']['method'] == sg.NEAREST
    assert plans['001']['can_confirm'] and plans['1']['can_confirm']
    changed_values = {m: g.assign(observed=g.observed+200, background=g.background-20) for m,g in rows.items()}
    assert station_bulk.plan_station_matches(changed_values, [sg.EXACT, sg.NEAREST], task) == plans
    changed = rows[sg.NEAREST].loc[rows[sg.NEAREST].station == '1'].copy()
    changed.loc[changed.index[0], 'time'] += pd.Timedelta(minutes=1)
    with pytest.raises(ValueError, match='冻结的观测时刻'):
        station_bulk.frozen_station_rows(changed, plans['1'], task)
    task['station_acceptance_plans'] = plans
    task['mutation_reservation'] = dict(status='INSUFFICIENT', station_preflight='native_record_reservation_v1')
    for key in ('001', '1'):
        plans[key]['confirmation_sealed'] = True
    task['station_screening_keys'] = {'observation':[('001', plans['001']['observation_times'][-1])]}
    task['mutation_budget'] = dict(wall_seconds=60, objective_limit=12, proposal_limit=64, total_call_limit=32)
    decisions = {}
    def inspect(scan, task_id, selected_task, frame, request, folder, progress, queues, **kwargs):
        key = str(frame.station.iloc[0])
        decisions[key] = (request['time_matching'], request['recommendation_isolation']['status'])
        assert request['time_matching'] in selected_task['recipes'][0]
        assert list(queues) == [request['time_matching']]
        raise ValueError('stop after checking frozen search inputs')
    monkeypatch.setattr(local_search, 'run_paired', inspect)
    result = sg.run(scan, 'fusion', task, tmp_path/'paired', None, None)
    ledger = pd.read_csv(BytesIO(dict(result['files'])[station_bulk.CSV_NAME]), dtype={'station':str}).set_index('station')
    assert ledger.loc['1', 'acceptance_status'] == 'READY'
    assert ledger.loc['1', 'time_matching'] == sg.NEAREST and ledger.loc['001', 'time_matching'] == sg.EXACT
    assert ledger.loc['1', 'denominator'] == sum(plans['1']['split']['selection_counts'])
    assert ledger.loc['short', 'acceptance_status'] == 'TRIAL_ONLY'
    assert ledger.loc['short', 'confirmation_shortfalls'] != '[0, 0, 0]'
    assert decisions['001'] == (sg.EXACT, 'INSUFFICIENT')
    assert decisions['1'] == (sg.NEAREST, 'RESERVED')
    assert decisions['B'] == (sg.EXACT, 'INSUFFICIENT')
    assert result['station_score_coverage']['ready'] == 8


def test_unseen_history_extends_fitting_without_moving_either_score_window(tmp_path):
    from ecodata.desktop import station_bulk as bulk, station_grid as sg
    scan, task = station_task(tmp_path, "CSV", periods=32)
    actual = pd.read_csv(tmp_path / 'stations.csv', dtype={'station':str})
    complete = sg.load(scan, task, table_data=actual.loc[actual.station.eq('001')])[sg.EXACT]
    early_sample = complete.iloc[12:].reset_index(drop=True)
    sealed = bulk.plan_station_matches({sg.EXACT:early_sample}, [sg.EXACT], task)['001']
    sealed['confirmation_sealed'] = True
    protected = {'observation': [('001', complete.time.iloc[0].isoformat())]}
    expanded, plan = bulk.supplement_fitting_history(complete, early_sample, sealed,
        dict(task, minimum_training=18), dict(station_preflight_protected_keys=protected))
    assert plan['can_confirm'] and plan['confirmation_sealed']
    assert plan['split']['train_end'] >= 18
    assert complete.time.iloc[0] not in expanded.time.tolist()
    for key in ('train_end', 'selection_end'):
        assert sealed['times'][sealed['split'][key]:] == plan['times'][plan['split'][key]:]
    # Exact matching is sufficient in both score windows. Older, off-clock
    # observations can repair fitting without changing those score records.
    neighbours = complete.copy()
    neighbours.iloc[:12, neighbours.columns.get_loc('time')] -= pd.Timedelta(minutes=7)
    mixed, updated = bulk.supplement_fitting_history(early_sample, early_sample, sealed,
        dict(task, minimum_training=18), {}, nearest=neighbours)
    assert updated['fit_nearest_supplement'] == 12 and updated['can_confirm']
    assert not mixed.time.duplicated().any() and not mixed.grid_time.duplicated().any()
    assert (mixed.observation_time_matching.iloc[updated['split']['train_end']:] == sg.EXACT).all()
    for key in ('train_end', 'selection_end'):
        assert sealed['observation_times'][sealed['split'][key]:] == updated['observation_times'][updated['split'][key]:]
    _, denied = bulk.supplement_fitting_history(early_sample, early_sample, sealed, dict(task, minimum_training=18), {})
    assert not denied['can_confirm'] and denied['split']['training_shortfall'] == 18-sealed['split']['train_end']
    limited = complete.iloc[:8]
    incomplete = bulk.plan_station_matches({sg.EXACT:limited}, [sg.EXACT], task)
    assert not incomplete['001']['can_confirm']
    exposure = {'observation': [('001', complete.time.iloc[12].isoformat())]}
    supplemented = bulk.additional_station_matches({sg.EXACT:complete}, [sg.EXACT], task,
        dict(station_acceptance_plans=incomplete, station_screening_keys=exposure), ['001'])['001']
    assert supplemented['can_confirm'] and not supplemented.get('confirmation_sealed')
    assert complete.time.iloc[12].isoformat() not in supplemented['observation_times'][supplemented['split']['train_end']:]
    old_scoring = limited.time.iloc[incomplete['001']['split']['train_end']:]
    used = {'observation':[('001', t.isoformat()) for t in old_scoring]}
    reduced = bulk.additional_station_matches({sg.EXACT:limited}, [sg.EXACT], task,
        dict(station_acceptance_plans=incomplete, station_screening_keys=used), ['001'])['001']
    assert len(reduced['times']) < len(incomplete['001']['times'])
    assert not reduced['can_confirm'] and reduced['split']['reason']
    assert not set(t.isoformat() for t in old_scoring).intersection(reduced['observation_times'][reduced['split']['train_end']:])


def test_time_support_for_interval_station_inputs():
    from ecodata.desktop import station_grid as sg
    assert sg.station_temporal_semantics([{'time_cell_methods':['sum']}, {}], 'precipitation_amount') == 'accumulation'
    assert sg.station_temporal_semantics([{}, {}], 'precipitation_amount') == 'accumulation'
    assert sg.station_temporal_semantics([{'cell_methods':'time: mean'}, {'temporal_semantics':'instantaneous'}], 'air_temperature') == 'conflicting'
    assert sg.station_temporal_semantics([{}, {'temporal_semantics':'instantaneous'}], 'air_temperature') == 'instantaneous'


def test_qc_rejection_is_checked_before_picking_nearest_record(tmp_path):
    from ecodata.desktop import station_grid as sg
    scan, task = station_task(tmp_path, 'CSV')
    actual = pd.read_csv(tmp_path/'stations.csv', dtype={'station':str})
    station = actual.loc[actual.station.eq('001')].copy().assign(qc_flag='VALID')
    target = station.index[3]
    replacement = station.loc[[target]].copy()
    replacement['time_utc'] = (pd.to_datetime(replacement.time_utc)-pd.Timedelta(minutes=7)).astype(str)
    station.loc[target, 'qc_flag'] = 'REJECTED'
    results = sg.load(scan, task, table_data=pd.concat([station,replacement]), acceptance=True)
    model_time = pd.Timestamp(station.loc[target, 'time_utc']).tz_localize(None)
    assert not results[sg.EXACT].grid_time.eq(model_time).any()
    match = results[sg.NEAREST].loc[results[sg.NEAREST].grid_time.eq(model_time)].iloc[0]
    assert match.qc_flag == 'VALID' and match.time == model_time - pd.Timedelta(minutes=7)


def test_fixed_score_csv_survives_error_materializing_final_archive(tmp_path, monkeypatch):
    from pathlib import Path
    from ecodata.desktop import station_bulk, station_grid
    scan, task = station_task(tmp_path, "Parquet")
    task["station_baseline"] = True
    monkeypatch.setattr(station_bulk, "BATCH_ROWS", 13)
    old_read = Path.read_bytes
    def archive_error(path):
        if path.name.startswith("station-grid-") and path.parent.name.startswith("station-pairing-"):
            raise MemoryError("insufficient space for complete output archive")
        return old_read(path)
    monkeypatch.setattr(Path, "read_bytes", archive_error)
    with pytest.raises(MemoryError, match="archive"):
        station_grid.run(scan, "fusion", task, tmp_path/"run", None, None)
    table = pd.read_csv(tmp_path/"run"/station_bulk.CSV_NAME)
    assert len(table) == 11 and table.RMSE.notna().sum() == 8
