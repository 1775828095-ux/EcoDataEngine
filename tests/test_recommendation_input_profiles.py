import json
from types import SimpleNamespace

import pandas as pd

from ecodata.desktop import recommendations, service, station_recommendation


def test_outbound_field_profile_is_bound_to_variable_and_keeps_private_values_local():
    data = dict(name="rain", unit="mm", type="float32", dimensions=["time", "lat", "lon"],
                shape=[3, 2, 4], standard_name="precipitation_amount", values=["PRIVATE_SENTINEL"])
    scan = dict(rows=[dict(format="NetCDF", dimensions={"unused_level": 10}, fields=[data],
                           coordinate_reference={"status": "declared", "authority": "EPSG:4326"},
                           resolution=dict(time_seconds=86400, x=0.5, y=0.5))],
                station_reserved_fields={(0, "rain", None, None)})
    protocol = recommendations.make_field_workflow_protocol(scan, dict(fields=["D1.F1"]), {}, {})
    task = dict(id="T", graph_protocol={"source_count": 1}, field_workflow_protocol=protocol)
    catalogue = recommendations.shared_algorithm_catalogue()
    approved = service.preview(dict(stage="station_proposal", tasks=[task], shared_algorithm_catalogue=catalogue))
    messages = json.loads(approved.body)["messages"]
    request = json.loads(next(message["content"] for message in messages if message["role"] == "user"))
    source, = request["tasks"][0]["field_workflow_protocol"]["sources"]
    profile = source["field_profile"]
    assert source["protected"] and source["field_id"] == "D1.F1"
    assert profile["unit"] == "mm" and profile["type"] == "float32"
    assert profile["dimensions"] == data["dimensions"] and profile["shape"] == data["shape"]
    assert profile["coordinate_reference"]["authority"] == "EPSG:4326"
    assert profile["time_resolution"] == 86400 and profile["spatial_resolution"] == [0.5, 0.5]
    assert profile["coverage_continuity"] == "unverified"
    assert b"PRIVATE_SENTINEL" not in approved.body and b"unused_level" not in approved.body
    assert "protected=true" in messages[0]["content"]
    assert "clip_mode=nan" in messages[0]["content"] and "全部固定评分点" in messages[0]["content"]
    algorithm = request["shared_algorithm_catalogue"]["constraint.series_nonnegative"]
    assert algorithm["input_ports"] and algorithm["output_port"] and algorithm["version"]


def test_station_profiles_use_only_retained_pairs_and_report_missing_ratio_support():
    dates = pd.date_range("2000-01-01", periods=3)
    training = pd.DataFrame(dict(station=["A"] * 3 + ["B"] * 3, grid_time=[*dates, *dates],
                                 background=[0, 0, 0, 1, 2, 3], observed=[0, 0, 1, 2, 2, 2]))
    task = dict(context={"pair_details": []}, source_sample_counts={}, graph_protocol={"version": "v1"})
    # No holdout frames or labels are available to this call.
    execution = dict(quantity="precipitation_amount", unit="mm")
    result = station_recommendation.training_evidence(task, execution, SimpleNamespace(training=training))
    summary = result["graph_protocol"]["training_summary"]
    source = result["graph_protocol"]["prepared_input"]
    assert source["dimensions"] == ["time"] and not source["application_observations_available"]
    assert source["variable"] == "precipitation_amount" and source["unit"] == "mm"
    assert summary["basis"] == "paired_finite_training_points_only"
    assert summary["station_count"] == 2 and summary["matched_points"] == 6
    assert summary["zero_observation_points"] == 2 and summary["zero_background_points"] == 3
    assert summary["min_station_training_samples"] == summary["max_station_training_samples"] == 3
    assert summary["stations_with_monthly_ratio"] == 0 and not summary["monthly_ratio_available"]
    assert summary["stations_with_mean_ratio"] == 1 and summary["stations_with_constant_background"] == 1
    assert summary["uniform_training_step_seconds"] == 86400
    training.loc[0, "grid_time"] -= pd.Timedelta(hours=1)
    training["latitude"], training["longitude"] = 43.0, 12.0
    result = station_recommendation.training_evidence(task, execution, SimpleNamespace(training=training))
    assert result["graph_protocol"]["training_summary"]["uniform_training_step_seconds"] is None
    assert result["graph_protocol"]["prepared_input"]["dimensions"] == ["time", "lat", "lon"]


def test_reporting_clock_uses_only_explicit_header_evidence(tmp_path):
    import netCDF4
    import pyarrow as pa
    import pyarrow.parquet as pq

    from ecodata.algorithms.daily_resources import CPC_PRODUCT
    from ecodata.desktop.scan import scientific
    from ecodata.desktop.time_metadata import netcdf_reporting_clock, parquet_reporting_clock

    parquet_path = tmp_path / "station.parquet"
    schema = pa.schema([
        pa.field("time_utc", pa.string(), metadata={b"time_basis": b"reported calendar date, not UTC instant"}),
        pa.field("observation_time_local", pa.string()), pa.field("rain", pa.float64())],
        metadata={b"time_basis": b"reported_daily_date", b"misc": b"PRIVATE_SENTINEL"})
    pq.write_table(pa.Table.from_arrays([["2007-01-01"], ["07:00"], [321.0]], schema=schema), parquet_path)
    nc_path = tmp_path / "analysis.nc"
    with netCDF4.Dataset(nc_path, "w") as nc:
        nc.createDimension("time", 2)
        nc.source = CPC_PRODUCT
        nc.history = "PRIVATE_SENTINEL"
        time = nc.createVariable("time", "f8", ("time",))
        time.standard_name, time.units = "time", "days since 2007-01-01"
        time[:] = [0, 1]
        nc.createVariable("rain", "f8", ("time",))[:] = [123, 321]
    rows = []
    for path, fmt in [(parquet_path, "Parquet"), (nc_path, "NetCDF")]:
        row = dict(name=path.name, format=fmt, fields=[], resolution={}, basis=[], roles=[])
        scientific(row, path)
        rows.append(row)
    protocol = recommendations.make_field_workflow_protocol(
        dict(rows=rows), dict(fields=["D1.F3", "D2.F2"]), {}, {})
    station, grid = [s["field_profile"]["reporting_clock"] for s in protocol["sources"]]
    assert station["label_basis"] == grid["label_basis"] == "reported_daily_date"
    assert not station["represents_utc_instant"] and not grid["represents_utc_instant"]
    assert station["local_observation_time_column"] == "observation_time_local"
    assert "accumulation_end_utc" not in station and grid["accumulation_end_utc"] == "12:00"
    assert station["bounds_status"] == grid["bounds_status"] == "not_declared"
    assert "PRIVATE_SENTINEL" not in json.dumps(protocol)
    assert parquet_reporting_clock(pa.schema([("time_utc", pa.string())]))["label_basis"] == "unknown"
    conflict = schema.with_metadata({b"time_basis": b"UTC"})
    assert parquet_reporting_clock(conflict)["label_basis"] == "unknown"
    unknown = netcdf_reporting_clock(dict(source="unknown product"), "time_bnds", ["time"])
    assert unknown["bounds_status"] == "declared_missing" and "accumulation_end_utc" not in unknown
    assert netcdf_reporting_clock({}, "bnds", ["bnds"])["bounds_status"] == "declared_unverified"
