"""Small on-disk NetCDF fixtures exercise the file audit, never a WRF simulation."""
from datetime import datetime
import json
import sys

import numpy as np
import pytest

nc = pytest.importorskip("netCDF4")
from tools.downstream import wrf_readback as check

START = "2022-05-11_12:00:00"


def field(path, stage, sst):
    with nc.Dataset(path, "w") as ds:
        ds.GRID_ID = 1
        ds.START_DATE = START
        ds.TITLE = "OUTPUT FROM REAL_EM V4" if stage == "wrfinput" else "OUTPUT FROM WRF V4"
        ds.createDimension("Time", 1)
        ds.createDimension("DateStrLen", len(START))
        ds.createDimension("south_north", 1)
        ds.createDimension("west_east", 3)
        ds.createVariable("Times", "S1", ("Time", "DateStrLen"))[0] = np.array(list(START), dtype="S1")
        suffix = "_M" if stage == "met_em" else ""
        values = {"XLAT"+suffix: [30]*3, "XLONG"+suffix: [-75, -74, -73], "LANDMASK": [0, 1, 0],
                  "SEAICE": [0, 0, .3], "T2": [288]*3, "SST": [sst, 280, 270]}
        for name, value in values.items():
            var = ds.createVariable(name, "f4", ("Time", "south_north", "west_east"))
            var[:] = value
        ds["SST"].units = "K"


@pytest.fixture
def manifest(tmp_path, monkeypatch):
    plan = dict(start_utc=START, decision="applied", delivery="target.nc", oisst="oisst.nc")
    field(tmp_path/"target.nc", "delivery", 291)
    (tmp_path/"oisst.nc").write_bytes(b"lookup stub")

    def lookup(path, stamp, frame):
        assert path.name == "oisst.nc" and stamp == datetime.fromisoformat(START)
        return np.full((1, 3), 292.), np.zeros((1, 3))

    monkeypatch.setattr(check, "oisst_lookup", lookup)
    for arm, value in [("single", 288), ("fixed", 290), ("delivered", 291)]:
        plan[arm] = {}
        for key in (*check.STAGES, *check.CONTROLS):
            name = f"{arm}_{key}"
            plan[arm][key] = name
            if key in check.STAGES:
                field(tmp_path/name, key, value)
            else:
                (tmp_path/name).write_bytes(b"unchanged")
    path = tmp_path/"plan.json"
    path.write_text(json.dumps(plan), encoding="utf8")
    return path


def test_changed_and_explicit_fallback(manifest):
    report = check.audit(manifest)
    assert report["issues"] == [] and len(report["stages"]) == 9
    last = report["stages"][-1]
    assert last["vs_single"]["changed"] == 1 and last["vs_target"]["changed"] == 0
    assert last["vs_single"]["sst_max_abs_K"] == 3.
    for name in ["target.nc", *(f"delivered_{s}" for s in check.STAGES)]:
        with nc.Dataset(manifest.parent/name, "a") as ds:
            ds["SST"][0, 0, 0] = 288
    assert any("decision" in issue for issue in check.audit(manifest)["issues"])
    plan = json.loads(manifest.read_text())
    plan["decision"] = "fallback"
    manifest.write_text(json.dumps(plan))
    assert check.audit(manifest)["issues"] == []


@pytest.mark.parametrize("file, key, col, value, issue", [
    ("fixed_met_em", "T2", 0, 281, "changed met_em T2"),
    ("fixed_met_em", "SST", 0, 289, "fixed/met_em: SST"),
    ("delivered_wrfinput", "SST", 0, 288, "delivered/wrfinput: SST"),
    ("delivered_wrfout", "SST", 0, 290, "delivered/wrfout: SST"),
    ("delivered_wrfout", "LANDMASK", 0, 1, "control masks"),
    ("delivered_wrfinput", "SEAICE", 0, .7, "control masks"),
    ("fixed_met_em", "SST", 1, 285, "excluded SST"),
    ("fixed_wrfinput", "SST", 2, 285, "excluded SST"),
])
def test_rejects_uncontrolled_changes_and_lost_updates(manifest, file, key, col, value, issue):
    with nc.Dataset(manifest.parent/file, "a") as ds:
        ds[key][0, 0, col] = value
    assert any(issue in item for item in check.audit(manifest)["issues"])


@pytest.mark.parametrize("key, error", [("XLAT", "grid mismatch"), ("SST", "missing SST"),
                                       ("units", "in K"), ("Times", "initialization time")])
def test_invalid_frames_fail_closed(manifest, key, error):
    with nc.Dataset(manifest.parent/"delivered_wrfout", "a") as ds:
        if key == "units":
            ds["SST"].units = "C"
        elif key == "Times":
            ds[key][0, 9] = b"2"
        else:
            ds[key][0, 0, 0] = 40 if key == "XLAT" else np.nan
    with pytest.raises(ValueError, match=error):
        check.audit(manifest)


def test_controls_and_missing_evidence(manifest, monkeypatch):
    (manifest.parent/"fixed_wrfbdy_d01").write_bytes(b"edited")
    assert "fixed: changed wrfbdy_d01" in check.audit(manifest)["issues"]
    plan = json.loads(manifest.read_text())
    plan["delivery"] = plan["delivered"]["wrfout"]
    manifest.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="independent"):
        check.audit(manifest)
    plan["single"]["met_em"] = "absent.nc"
    manifest.write_text(json.dumps(plan))
    out = manifest.parent/"report.json"
    monkeypatch.setattr(sys, "argv", ["wrf_readback", str(manifest), str(out)])
    with pytest.raises(SystemExit):
        check.main()
    assert "absent.nc" in json.loads(out.read_text(encoding="utf8"))["issues"][0]


def test_reused_history_is_not_an_independent_readback(manifest):
    plan = json.loads(manifest.read_text())
    plan["delivered"]["wrfout"] = plan["single"]["wrfout"]
    manifest.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="reused file"):
        check.audit(manifest)


def test_archive_outside_support_changes_are_retained():
    support = np.array([[True, False, False]])
    field = dict(SST=np.array([[290, 280, 270]]), LANDMASK=np.array([[0, 1, 1]]),
                 SEAICE=np.array([[0, .2, 0]]), XLAT=np.array([[30, 30, 30]]),
                 XLONG=np.array([[-75, -74, -73]]))
    result = check.sst_delta(field, dict(field, SST=np.array([[290, 271, 272]])), support)
    assert result["changed"] == 0 and result["changed_outside"] == 2
    assert result["changed_outside_land_ice"] == 1
    with pytest.raises(ValueError, match="empty SST support"):
        check.sst_delta(field, field, np.zeros_like(support))
