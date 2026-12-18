"""Native GWF/GWT/GWE cases use the installed solver, never a simulated process."""
import io
import json
import os
from pathlib import Path
import zipfile

import numpy as np
import pytest
import xarray as xr

from ecodata.desktop import modflow6
from ecodata.desktop.scan import Scanner
from ecodata.models.adapters.modflow6_domain import Domain
from ecodata.models.adapters.modflow6_coupled import build
from ecodata.desktop.modflow6_results import solve
from tools.generate_modflow6_advanced import example

ROOT = Path(__file__).resolve().parents[1]/"examples/modflow6"
solver = pytest.mark.skipif(not os.environ.get("ECODATA_MF6_EXE"),reason="requires installed MODFLOW 6")


def run(name,solve_now=True):
    scan,_ = Scanner().scan(str(ROOT/name),shallow=True)
    prepared = modflow6.prepare(scan,lambda _:None)
    result = modflow6.execute(scan,prepared,lambda _:None,solve=solve_now)
    files = dict(result["files"])
    return files, json.loads(files["modflow6_manifest.json"])


def test_export_only():
    files,manifest = run("coupled-disv.nc",False)
    assert not manifest["validation"]["official_model_run"]
    assert "gwf.hds" not in files
    assert {"gwf.disv","gwf.sto","gwf.wel","gwf.riv","gwf.lak","gwt.lkt","gwe.lke",
            "gwf_gwt.exg","gwf_gwe.exg"}.issubset(manifest["files"])


@solver
@pytest.mark.parametrize("name",["coupled-dis.nc","coupled-disv.nc","layered-fusion.zip","mesh-fusion.zip"])
def test_coupled_download(name,tmp_path):
    from flopy.mf6 import MFSimulation
    files,manifest = run(name)
    for key in manifest["files"]:
        (tmp_path/key).write_bytes(files[key])
    sim = MFSimulation.load(sim_ws=tmp_path,verbosity_level=0)
    model = sim.get_model("gwf")
    assert model.modelgrid.nlay==2 and sim.tdis.nper.get_data()==3
    assert manifest["transient"] == [0,1,1]
    assert [model.wel.stress_period_data.get_data(i)["q"][0] for i in range(3)]==[-1,-8,-4]
    report = manifest["solver"]
    assert report["normal_termination"] and report["times_days"]==[1,3,5,7,9,11]
    assert all(m["max_abs_discrepancy_percent"]<=.1 for m in report["models"].values())
    for key in ("wel","riv","lak"):
        assert report["models"]["gwf"][key+"_peak_m3_day"] > 0
    ds = xr.load_dataset(io.BytesIO(files["simulation_results.nc"]),engine="scipy",decode_timedelta=False)
    assert ds.sizes["layer"]==2 and ds.sizes["elapsed_days"]==6
    np.testing.assert_allclose(ds.lake_stage.values[:,0],[11.8,11.9,11.9,11.6,11.6,11.6])
    for key in ("head","concentration","temperature"):
        values = ds[key].values
        assert np.isfinite(values).all()
        assert np.max(np.abs(values[-1]-values[0]))>1.e-10
    if name.endswith(".zip"):
        fields = json.loads(files["modflow6_fusion.json"])["fields"]
        assert [f["scope"]["layer"] for f in fields]==[0,1]
        assert all(f["changed_cells"]==36 and f["pairs_after"]==684 and f["overlap"]==0 for f in fields)
        with zipfile.ZipFile(ROOT/name) as z:
            a,b,c = [xr.load_dataset(io.BytesIO(z.read(n+".nc")),engine="scipy").hydraulic_conductivity
                     for n in ("main","support","extra")]
        np.testing.assert_allclose(model.npf.k.array,a.fillna(b).fillna(c).values,rtol=1.e-7)


@solver
@pytest.mark.parametrize("solute,heat,lake",[(0,0,0),(0,0,1),(1,0,1),(0,1,1),(1,1,0)])
def test_optional_modules(solute,heat,lake):
    d = Domain(example(False,solute,heat,lake))
    report,_ = solve(build(d),d)
    assert ("gwt" in report["models"])==bool(solute)
    assert ("gwe" in report["models"])==bool(heat)


@solver
def test_pump_shutoff():
    ds = example(False,False,False,False)
    ds.well_rate.values[1] = np.nan
    d = Domain(ds)
    _,outputs = solve(build(d),d)
    import csv
    rows = list(csv.DictReader(io.StringIO(outputs["gwf_budget.csv"].decode())))
    assert [float(r["WEL(WEL)_OUT"]) for r in rows]==[1,0,0,4,4,4]


@pytest.mark.parametrize("fault,reason",[
    ("bottom","层厚"),("chd","定水头"),("leak","湖床"),("well","wel_concentration"),
    ("river","河床"),("solute","非负|范围"),("heat","绝对零度"),("storage","specific_storage"),
    ("units","m3/day"),("time","nstp"),("face","顶点"),("unknown","未绑定"),
    ("mask","验收数据"),("period","连续编号")])
def test_rejections(fault,reason):
    ds = example(True)
    if fault=="bottom": ds.bottom.values[1] = 8
    if fault=="chd": ds.constant_head.values[1] = np.nan
    if fault=="leak": ds.lake_leakance.values[:] = np.nan
    if fault=="well": del ds["wel_concentration"]
    if fault=="river": ds.river_bottom.values[0,0,22] = 20.
    if fault=="solute": ds.initial_concentration.values[0,0] = -1.
    if fault=="heat": ds.initial_temperature.values[0,0] = -300.
    if fault=="storage": del ds["specific_storage"]
    if fault=="units": ds.well_rate.attrs["units"]="m3/s"
    if fault=="time": ds.nstp.values[1] = 1.5
    if fault=="face": ds.cell_vertices.values[0,0] = 999
    if fault=="unknown": ds["unused_well"]=ds.well_rate
    if fault=="mask": ds.attrs["split"]="final"
    if fault=="period": ds=ds.assign_coords(period=[1,2,3])
    with pytest.raises(ValueError,match=reason):
        Domain(ds)
