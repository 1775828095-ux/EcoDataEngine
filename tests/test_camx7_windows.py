from datetime import datetime
import json
from pathlib import Path

import pytest

from ecodata.interface import camx7_windows as w


def test_control_clock_and_expected_windows(tmp_path):
    assert w.clock("2019, 05, 15, 2400") == datetime(2019, 5, 16)
    with pytest.raises(ValueError):
        w.clock("2019,05,15,0160")
    with pytest.raises(ValueError):
        w.flag_time(2019366, 0)
    control = tmp_path / "CAMx.in"
    control.write_text("""&CAMx_Control
Time_Zone = 6,
Start_Date_Hour = 2019,05,15,0000,
End_Date_Hour = 2019,05,15,2400,
Restart = .false.,
Number_of_Grids = 3,
Diagnostic_Error_Check = .false.,
Point_Emissions = .true.,
Gridded_Emissions = .true.,
Boundary_Conditions = '../escape.nc',
/
""", encoding="ascii")
    found, = w.inventory(tmp_path)
    assert found["status"] == "blocked"
    assert found["start_utc"] == "2019-05-15T06:00:00+00:00"
    assert found["end_utc"] == "2019-05-16T06:00:00+00:00"
    assert "outside" in found["issues"]["Boundary_Conditions"]
    assert {"Initial_Conditions", "Met3D_Grid(3)", "Point_Sources(1)",
            "Emiss_Grid(3,1)"} <= found["issues"].keys()
    assert [r["status"] for r in w.texas([found])] == ["blocked", "no_match", "no_match"]
    assert w.texas([found, found])[0]["status"] == "ambiguous"
    candidate = dict(found, issues={}, status="prechecked",
                     dependencies={"Chemistry_Parameters": {"version": "7.2"}})
    assert w.texas([candidate])[0]["status"] == "needs_native_review"
    assert w.texas([dict(candidate, hours_west=5)])[0]["status"] == "blocked"


def test_no_scripts_and_no_ambiguous_assignments(tmp_path):
    for line in ["Time_Zone=0,\ntime_zone=6,", "Header = '$PROJECT',", "run.sh"]:
        file = tmp_path / "CAMx.in"
        file.write_text("&CAMx_Control\n"+line+"\n/\n", encoding="ascii")
        assert w.inventory(tmp_path)[0]["status"] == "blocked"


def test_restart_streams_and_missing_indices():
    values = dict(Restart=".true.", Number_of_Grids="2", Gridded_Emissions=".false.",
                  Point_Emissions=".true.")
    required = w.dependencies(values)
    assert {"Master_Grid_Restart", "Nested_Grid_Restart"} <= required
    assert "Initial_Conditions" not in required
    values["Point_Sources(2)"] = "'point.nc'"
    with pytest.raises(ValueError, match="sequence"):
        w.dependencies(values)


def test_clock_validates_all_fields_and_continuity(tmp_path):
    nc = pytest.importorskip("netCDF4")
    path = tmp_path / "times.nc"
    with nc.Dataset(path, "w") as ds:
        for name, n in (("t", 2), ("v", 2), ("pair", 2)):
            ds.createDimension(name, n)
        ds.ITZON, ds.SDATE, ds.STIME, ds.TSTEP = 6, 2019135, 0, 10000
        field = ds.createVariable("TFLAG", "i4", ("t", "v", "pair"))
        field[:, :, 0] = 2019135
        field[0, :, 1] = 0
        field[1, :, 1] = 10000
    start, end = datetime(2019, 5, 15), datetime(2019, 5, 15, 1)
    assert w.time_check(path, "Met3D_Grid(1)", start, end, 6, False)["count"] == 2
    with pytest.raises(ValueError, match="ITZON"):
        w.time_check(path, "Met3D_Grid(1)", start, end, 0, False)
    with pytest.raises(ValueError, match="coverage"):
        w.time_check(path, "Met3D_Grid(1)", start, end.replace(hour=2), 6, False)
    tomorrow = start.replace(day=16), end.replace(day=16)
    with pytest.raises(ValueError, match="Emissions"):
        w.time_check(path, "Point_Sources(1)", *tomorrow, 6, False)
    assert w.time_check(path, "Point_Sources(1)", *tomorrow, 6, True)["date_override"]
    with pytest.raises(ValueError, match="Emissions"):
        w.time_check(path, "Point_Sources(1)", tomorrow[0].replace(hour=5),
                     tomorrow[1].replace(hour=6), 6, True)
    with nc.Dataset(path, "a") as ds:
        ds.variables["TFLAG"][1, 1, 1] = 20000
    with pytest.raises(ValueError, match="conflicting"):
        w.time_check(path, "Point_Sources(1)", start, end, 6, False)


def test_archived_benchmark_is_not_texas():
    archive = Path(__file__).resolve().parents[1] / "docs/validation/downstream/followup"
    tx = json.loads((archive / "tx19/manifest.json").read_bytes())
    report = json.loads((archive / "camx7/inventory.json").read_bytes())
    assert report["cold"]["end_utc"] == report["restart"]["start_utc"]
    assert tx["sites"]["holdout"] == 9
    assert [c["proposed_start_utc"] for c in tx["cases"]] == [d.isoformat() for d in w.TEXAS]
    assert all(r["status"] == "no_match" for r in report["texas2019"])
    for key in ("cold", "restart"):
        info = report[key]
        assert info["status"] == "review_dates" and len(info["warnings"]) == 3
        assert not info["issues"] and not info["native_verified"]
        assert len(info["dependencies"]) == 16

    audit = report["archived"]
    assert audit["archive_only"] and audit["prepared_inputs_identical"]
    assert audit["common_ozone_values"] == 91*158 and audit["identical_first_hour"]
    prior = json.loads((archive / "window/verification.json").read_bytes())["runs"]["original"]
    assert audit["runs"][1]["receipt_sha256"] == prior["receipt_sha256"]
    assert audit["runs"][1]["output_sha256"] == prior["files"]
