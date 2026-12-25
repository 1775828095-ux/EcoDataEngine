"""End-to-end candidate choice, immutable automatic output and export receipts."""
from pathlib import Path
from zipfile import ZipFile
import json
import io
import os

import numpy as np
import pytest
import xarray as xr

from ecodata.desktop import modflow6, modflow6_choices
from ecodata.desktop.result_summary import candidate_options
from ecodata.desktop.scan import Scanner
from ecodata.desktop.service import bundle

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "modflow6"


def run(source, solve=False):
    scan, _ = Scanner().scan(str(source), shallow=True)
    prepared = modflow6.prepare(scan, lambda _: None)
    result = modflow6.execute(scan, prepared, lambda _: None, solve=solve)
    return scan, result, candidate_options(result)


def read(raw):
    return xr.load_dataset(io.BytesIO(raw), decode_times=False, decode_timedelta=False)


@pytest.mark.parametrize("case", ["fusion", "benchmark", "layered-fusion", "mesh-fusion", "refined-fusion"])
def test_selected_native_project(tmp_path, case, monkeypatch):
    scan, result, options = run(EXAMPLES / (case + ".zip"))
    previous = dict(result["files"])
    assert len(options) >= 2
    assert options[0]["selected"] and options[0]["phase"] == "modflow6"
    assert len({r["key"] for r in options}) == len(options)
    assert len({r["task"] for r in options}) == sum(r["selected"] for r in options)
    from ecodata.desktop import modflow6_fusion
    monkeypatch.setattr(modflow6_fusion, "review", lambda *a, **kw: pytest.fail("review replayed"))
    monkeypatch.setattr(modflow6_fusion, "BlockedSearchValidation", lambda *a, **kw: pytest.fail("search replayed"))
    chosen = next(o for o in options if not o["selected"] and o["source_type"]=="单源")
    destination = tmp_path / "choice.zip"
    modflow6_choices.export(scan, result, chosen["key"], destination, lambda _:None)
    with ZipFile(destination) as z:
        assert z.testzip() is None and 'mfsim.nam' in z.namelist()
        manifest = json.loads(z.read("modflow6_manifest.json"))
        assert all(z.read(name) for name in manifest["files"])
        receipt = json.loads(z.read("selection.json"))
        assert receipt["chosen_key"] == chosen["key"]
        assert not receipt["selection_performed"] and not receipt["native_model_executed"]
        assert not receipt["default_product_comparison"]["same_values"]
        if case == "fusion":
            assert chosen["single_source"]=="primary"
            assert receipt["default_product_comparison"]["changed_cells"]==36
            original = read(previous["prepared_groundwater_grid.nc"])
            updated = read(z.read("prepared_groundwater_grid.nc"))
            from flopy.mf6 import MFSimulation
            z.extractall(tmp_path / "verified")
            gwf = MFSimulation.load(sim_ws=tmp_path / "verified", verbosity_level=0).get_model()
            np.testing.assert_allclose(gwf.npf.k.array[0], updated.hydraulic_conductivity.values[::-1],rtol=1e-7)
            assert not updated.hydraulic_conductivity.equals(original.hydraulic_conductivity)
            assert not manifest["fusion_fields"]
    assert dict(result["files"])==previous
    assert candidate_options(result)==options
    assert "selection.json" not in ZipFile(io.BytesIO(bundle(result))).namelist()


def test_controls_and_guardrails(tmp_path):
    _, _, singles = run(EXAMPLES / "groundwater_grid.nc")
    assert not singles
    source = tmp_path / "input.zip"
    source.write_bytes((EXAMPLES/"fusion.zip").read_bytes())
    scan, result, options = run(source)
    assert [o["source_type"] for o in options] == ["融合","单源"]
    target = tmp_path / "unchanged.zip"
    with pytest.raises(ValueError):
        modflow6_choices.export(scan, result, "arbitrary", target, lambda _:None)
    with pytest.raises(ValueError):
        modflow6_choices.export(scan, result, options[0]["key"], source, lambda _:None)
    source.write_bytes((EXAMPLES/"benchmark.zip").read_bytes())
    with pytest.raises(ValueError):
        modflow6_choices.export(scan, result, options[0]["key"], target, lambda _:None)
    assert not target.exists()


@pytest.mark.parametrize("solve", [False, True])
def test_desktop_dropdown_export(tmp_path, monkeypatch, solve):
    if solve and not os.getenv("ECODATA_MF6_EXE"):
        pytest.skip("No local solver configured")
    from PySide6.QtWidgets import QApplication, QFileDialog
    from ecodata.desktop.__main__ import Window
    from ecodata.core import credentials
    monkeypatch.setattr(credentials, 'load', lambda: '')
    monkeypatch.delenv('DEEPSEEK_API_KEY', raising=False)
    monkeypatch.setattr(Window, 'retry_experiment_archive', lambda self: None)
    monkeypatch.setattr(Window, 'archive_experiment', lambda *a, **kw:None)
    monkeypatch.setenv("QT_QPA_PLATFORM","offscreen")
    scan,result,options=run(EXAMPLES/"fusion.zip",solve)
    app=QApplication.instance() or QApplication([])
    w=Window()
    try:
        w.scan=scan
        w.tabs.setCurrentIndex(2)
        w.show_result(result,'modflow6')
        assert w.candidate_select.count()==2 and not w.candidate_select.isHidden()
        assert w.candidate_export.isEnabled()
        w.candidate_select.setCurrentIndex(1)
        w.language_button.click()
        assert w.candidate_select.currentData()['key']==options[1]['key']
        monkeypatch.setattr(w,'work',lambda fn,callback: callback(fn(lambda _: None)))
        for i in (1,0):
            w.candidate_select.setCurrentIndex(i)
            dest=tmp_path/f'choice{i}.zip'
            monkeypatch.setattr(QFileDialog,'getSaveFileName',lambda *a,**kw:(str(dest),'ZIP'))
            w.export_candidate_now()
            with ZipFile(dest) as z:
                receipt=json.loads(z.read("selection.json"))
                assert receipt["chosen_key"]==options[i]["key"]
                assert receipt["default_product_comparison"]["same_values"]==(i==0)
                assert receipt["native_model_executed"]==solve
                assert any(f.endswith(".hds") for f in z.namelist())==solve
    finally:
        w.batch_timer.stop()
        w.close()
        app.processEvents()
