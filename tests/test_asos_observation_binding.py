import pandas as pd
import pytest

from ecodata.desktop.asos_station import attach_asos_metadata
from ecodata.desktop.scan import tabular
from ecodata.desktop.station_bulk import station_columns
from ecodata.desktop.station_grid import EXACT, load, task_for


def test_tool_scan_completes_scoped_asos_readme(tmp_path):
    from zipfile import ZipFile
    from ecodata.desktop.asos_station import complete_asos_documents
    from ecodata.desktop.file_agent import FileTools

    path = tmp_path / "input.zip"
    with ZipFile(path, "w") as z:
        z.writestr("sites.csv", "station,valid,lon,lat,tmpc\nALB,2018-07-01 08:00,-74,42,20\n")
        z.writestr("README.md", "sites.csv | tmpc in Celsius, valid in UTC")
        z.writestr("other/README.md", "sites.csv | tmpc in Celsius, valid in America/New_York")
    tools = FileTools(path)
    try:
        assert tools.call("list_directory", {"path": ""})["ok"]
        assert tools.call("read_header", {"path": "sites.csv"})["ok"]
        log = []
        assert complete_asos_documents(tools, 2, log) == 3
        assert [event["path"] for event in log] == ["README.md"]
        assert complete_asos_documents(tools, 3, log) == 3
        scan = tools.scan()
        attach_asos_metadata(scan["rows"], scan["engineering_docs"])
        row = next(r for r in scan["rows"] if r["format"] == "CSV")
        assert row["station_clock"]["timezone"] == "UTC"
    finally:
        tools.close()


def raw_station(name="sites.csv"):
    raw = b"station,valid,lon,lat,tmpc\nALB,2018-07-01 08:00,-74,42,20\n"
    row = dict(name=name, format="CSV", fields=[], roles=[], resolution={}, basis=[], pending=[])
    tabular(row, raw, True)
    return row


def source(zone):
    return "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?data=tmpc&tz=" + zone


def test_asos_requires_evidence_for_this_file():
    row = raw_station()
    attach_asos_metadata([row], [("README.md", "other.csv " + source("UTC"))])
    assert "station_clock" not in row
    attach_asos_metadata([row], [("README.md", "sites.csv " + source("UTC") + "\n" + source("America/New_York"))])
    assert "station_clock" not in row
    assert row["pending"]


def test_asos_similar_filenames_cannot_share_clock_evidence():
    rows = [raw_station("sites.csv"), raw_station("more-sites.csv")]
    attach_asos_metadata(rows, [("README.md", "more-sites.csv " + source("UTC"))])
    assert "station_clock" not in rows[0]
    assert rows[1]["station_clock"]["timezone"] == "UTC"
    rows = [raw_station(), raw_station()]
    attach_asos_metadata(rows, [("README.md", "sites.csv " + source("UTC"))])
    assert all("station_clock" not in r for r in rows)


@pytest.mark.parametrize("conflict", [{"unit": "K"}, {"standard_name": "dew_point_temperature"}])
def test_asos_preserves_conflicting_scientific_metadata(conflict):
    row = raw_station()
    row["fields"][-1].update(conflict)
    attach_asos_metadata([row], [("README.md", "sites.csv " + source("UTC"))])
    assert "station_clock" not in row
    assert all(row["fields"][-1][k] == v for k, v in conflict.items())
    assert row["pending"]


def test_asos_requires_consistent_documented_units_and_timezone():
    row = raw_station()
    attach_asos_metadata([row], [("README.md", "sites.csv | tmpc in Kelvin, valid in UTC\n" + source("UTC"))])
    assert "station_clock" not in row
    attach_asos_metadata([row], [("README.md", "sites.csv | tmpc in Celsius, valid in America/Denver\n" + source("UTC"))])
    assert "station_clock" not in row
    attach_asos_metadata([row], [("README.md", "sites.csv | tmpc in Celsius, valid in UTC\n" + source("Etc/UTC"))])
    assert row["station_clock"]["timezone"] == "UTC"
    assert not row["pending"]


def test_asos_local_clock_and_celsius_feed_the_bound_grid(tmp_path):
    from netCDF4 import Dataset
    from ecodata.desktop.discovery import pair_units

    row = raw_station()
    attach_asos_metadata([row], [("README.md", "sites.csv " + source("America/New_York"))])
    path = tmp_path / "grid.nc"
    with Dataset(path, "w") as ds:
        for axis, values in (("time", [0, 1]), ("lat", [42, 43]), ("lon", [-74, -73])):
            ds.createDimension(axis, 2)
            v = ds.createVariable(axis, "f8", (axis,))
            v[:] = values
            if axis == "time":
                v.units = "hours since 2018-07-01 12:00:00"
        ds.createVariable("T", "f4", ("time", "lat", "lon"))[:] = 295.
    field = dict(name="T", standard_name="air_temperature", unit="K", dimensions=["time", "lat", "lon"])
    grid = dict(name="grid.nc", format="NetCDF", fields=[field])
    obs = row["fields"][-1]
    scan = {"rows": [row, grid]}
    task = task_for(scan, [(1, 0, field), (0, 0, obs)], "fusion", pair_units(grid, field, row, obs))
    frame = pd.DataFrame({"station": ["ALB","ALB"], "valid": ["2018-07-01 08:00","2018-07-01 09:00"],
                          "lat": [42,42], "lon": [-74,-74], "tmpc": ["20","M"],
                          "time": ["1990-01-01","1990-01-01"]})
    assert station_columns(frame.columns, task) == ["station", "valid", "lon", "lat", "tmpc"]
    with Dataset(path) as ds:
        pairs = load(scan, task, table_data=frame, grid_cache={"dataset": ds}, methods=[EXACT])[EXACT]
    assert len(pairs) == 1
    assert pairs.iloc[0].grid_time == pd.Timestamp("2018-07-01 12:00")
    assert pairs.iloc[0].observed == pytest.approx(293.15)
