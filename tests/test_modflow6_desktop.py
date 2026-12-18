import json
import os
from pathlib import Path
import time
import zipfile

import numpy as np
import pytest
import xarray as xr

from ecodata.desktop import modflow6
from ecodata.desktop.scan import Scanner
from ecodata.core.exceptions import SchemaError

SAMPLE = Path(__file__).resolve().parents[1] / "examples/modflow6/groundwater_grid.nc"


def inspect(path):
    scan, _ = Scanner().scan(str(path), shallow=True)
    return scan, modflow6.prepare(scan, lambda _: None)


@pytest.mark.parametrize("sample,solve", [
    (SAMPLE, False), (SAMPLE, True), (SAMPLE.with_name("benchmark.zip"), True),
    (SAMPLE.with_name("coupled-disv.nc"), True), (SAMPLE.with_name("layered-fusion.zip"), True),
    (SAMPLE.with_name("dynamic-lake.nc"), True), (SAMPLE.with_name("refined-fusion.zip"), True),
])
def test_desktop_export(tmp_path, monkeypatch, sample, solve):
    if solve and not os.environ.get("ECODATA_MF6_EXE"):
        pytest.skip("Set ECODATA_MF6_EXE to explicitly test a local solver")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    from PySide6.QtWidgets import QApplication, QFileDialog
    from ecodata.core import credentials
    from ecodata.desktop import __main__ as ui
    monkeypatch.setattr(credentials, "load", lambda: "")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    app = QApplication.instance() or QApplication([])
    w = ui.Window()
    errors = []
    monkeypatch.setattr(w, "error", errors.append)
    monkeypatch.setattr(w, "archive_experiment", lambda *a, **kw: None)
    dest = tmp_path / "desktop-result.zip"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **kw: (str(dest), ""))

    def wait():
        start = time.monotonic()
        while w.thread is not None:
            app.processEvents()
            time.sleep(.01)
            assert time.monotonic() - start < 90
        if errors:
            raise errors[0]

    try:
        assert ui.discovery.MODELS["modflow6"] == "MODFLOW 6" and "modflow6" in w.profiles
        w.path.setText(str(sample))
        w.set_decision_model("modflow6")
        assert w.model_button.text() == "目标模型 · MODFLOW 6"
        w.start_workflow()
        wait()
        assert w.tabs.currentIndex() == 1 and w.search_button.isEnabled()
        if solve:
            assert w.modflow_solve.isEnabled()
            w.modflow_solve.setChecked(True)
        w.continue_recommendations()
        wait()
        assert w.tabs.currentIndex() == 2 and w.export_button.isEnabled()
        w.export_now()
        wait()
        with zipfile.ZipFile(dest) as z:
            assert z.testzip() is None
            manifest = json.loads(z.read("modflow6_manifest.json"))
            if sample.name in ("coupled-disv.nc","layered-fusion.zip","dynamic-lake.nc","refined-fusion.zip"):
                if sample.name in ("dynamic-lake.nc","refined-fusion.zip"):
                    assert manifest["models"] == ["gwf","gwt","gwt2","gwe"]
                    assert manifest["grid"]["kind"] == "DISU"
                    assert "gwt2.ucn" in z.namelist()
                else:
                    assert manifest["models"] == ["gwf","gwt","gwe"]
                assert manifest["solver"]["normal_termination"]
                assert manifest["grid"]["nlay"] == 2
                assert "simulation_results.nc" in z.namelist()
                assert json.loads(z.read("desktop_issues.json")) == []
                return
            assert manifest["boundary_cells"] == (6 if sample == SAMPLE else 48)
            assert len(manifest["field_checks"]) == 6
            assert manifest["validation"]["official_model_run"] is solve
            if solve:
                from flopy.utils import HeadFile
                assert manifest["solver"]["abs_budget_discrepancy_percent"] < 0.1
                with HeadFile(z.extract("groundwater.hds", tmp_path)) as f:
                    head = f.get_data()[0]
                assert head.shape == ((3, 5) if sample == SAMPLE else (24, 30))
                assert np.all(np.diff(head, axis=1) < 0)
                assert np.allclose(head[:, [0,-1]], [10, 8])
                if sample == SAMPLE:
                    assert np.max(np.ptp(head, axis=0)) < 0.001
                else:
                    assert manifest["fusion_fields"] == ["hydraulic_conductivity"]
                    assert json.loads(z.read("modflow6_fusion.json"))["fields"][0]["default"] == "fusion"
                assert z.read("groundwater.cbc")
            else:
                assert "groundwater.hds" not in z.namelist()
            assert "mfsim.nam" in manifest["files"]
            assert all(z.read(name) for name in manifest["files"])
            assert json.loads(z.read("desktop_issues.json")) == []
        w.set_decision_model("wrf")
        assert w.modflow_prepared is None and not w.conversion_only.isHidden()
    finally:
        w.close()


@pytest.mark.parametrize("fault,expected", [
    ("unit", "m/day"), ("crs", "米制"), ("spacing", "delr"),
    ("boundary", "constant_head"), ("overlap", "bottom"),
    ("missing", "recharge"), ("ambiguous", "hydraulic_conductivity"),
])
def test_reject_invalid_input(tmp_path, fault, expected):
    ds = xr.load_dataset(SAMPLE)
    if fault == "unit":
        ds.recharge.attrs["units"] = "mm/day"
    if fault == "crs":
        ds.attrs["crs"] = "EPSG:4326"
    if fault == "spacing":
        ds.attrs["delr"] = 2
    if fault == "boundary":
        ds.constant_head[:] = np.nan
    if fault == "overlap":
        ds.bottom[:] = 20
    if fault == "missing":
        del ds["recharge"]
    if fault == "ambiguous":
        ds["hk"] = ds.hydraulic_conductivity
    ds.to_netcdf(tmp_path / "input.nc", engine="scipy")
    with pytest.raises((ValueError, SchemaError), match=expected):
        inspect(tmp_path)


def test_zip_orientation_and_stale_input(tmp_path):
    p = tmp_path / "input.zip"
    ds = xr.load_dataset(SAMPLE).sortby("x", ascending=False)
    ds.constant_head[0, 0] = 7.
    ds = ds.rename({"hydraulic_conductivity": "hk"})
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("data/sample.nc", bytes(ds.to_netcdf(engine="scipy")))
    scan, prepared = inspect(p)
    data = dict(modflow6.execute(scan, prepared, print)["files"])
    rows = [s.split() for s in data["groundwater.chd"].decode().splitlines()]
    assert any(r[:3] == ["1", "3", "5"] and float(r[3]) == 7 for r in rows)
    p.write_bytes(b"changed")
    with pytest.raises(ValueError):
        modflow6.execute(scan, prepared, print)
