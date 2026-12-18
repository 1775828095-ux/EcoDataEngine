"""Real DISU, solute isolation, reaction controls and dynamic lake checks."""
import io
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
import xarray as xr

from ecodata.desktop.modflow6 import prepare, execute
from ecodata.desktop.modflow6_results import solve
from ecodata.desktop.scan import Scanner
from ecodata.models.adapters.modflow6_domain import Domain
from ecodata.models.adapters.modflow6_coupled import build
from tools.generate_modflow6_transport import dynamic_lake, refined, mixture

EXAMPLES = Path(__file__).resolve().parents[1]/"examples/modflow6"
native = pytest.mark.skipif(not os.environ.get("ECODATA_MF6_EXE"),reason="requires MODFLOW 6")


def results(files):
    return xr.load_dataset(io.BytesIO(files["simulation_results.nc"]),engine="scipy",decode_timedelta=False)


def initial_fields():
    ds = dynamic_lake(24,30)
    ds.attrs["period_origin"] = "2020-01-01T00:00:00Z"
    fields = ["initial_head","initial_temperature","initial_concentration","initial_concentration_2"]
    support = ds[["top","bottom","node_layer","vertex_x","vertex_y","cell_vertices",*fields]].copy(deep=True)
    support.attrs.update(source_id="synthetic-support",modflow_role="support")
    index = np.arange(ds.sizes["node"])
    pattern = np.sin(index * 1.73)
    for name, center, amplitude, unit, scale, offset in zip(
            fields, [11.,15.,.001,.002], [.1,1.,.0001,.0002],
            ["m","K","mg/L","mg/L"], [1,1,1000,1000], [0,273.15,0,0]):
        ds[name].values[:] = center + amplitude*pattern
        support[name].values[:] = (ds[name].values + amplitude*.001)*scale + offset
        support[name].attrs["units"] = unit
        ds[name].values[index%20==1] = np.nan
    return ds,support


def scan_initial(tmp_path, ds, support):
    path = tmp_path/"initial.zip"
    with ZipFile(path,"w") as z:
        for key, data in (("primary",ds),("support",support)):
            z.writestr(key+".nc",bytes(data.to_netcdf(engine="scipy")))
    return Scanner().scan(str(path),shallow=True)[0]


@native
def test_initial_field_fusion_written_to_native_models(tmp_path):
    from flopy.mf6 import MFSimulation
    ds,support = initial_fields()
    scan = scan_initial(tmp_path,ds,support)
    messages = []
    def stop(message):
        messages.append(message["modflow6"])
        return {"action":"stop"}
    prepared = prepare(scan,lambda _:None,provider=stop)
    assert {m["model"] for m in messages} == {"MODFLOW 6 GWF","MODFLOW 6 GWE","MODFLOW 6 GWT"}
    files = dict(execute(scan,prepared,lambda _:None,solve=True)["files"])
    rows = json.loads(files["modflow6_fusion.json"])["fields"]
    assert len(rows)==8
    assert all(r["default"]=="fusion" and not r["overlap"] and r["changed_cells"] for r in rows)
    assert {r["scope"].get("solute_name") for r in rows} == {None,"Tracer A","Tracer B"}
    manifest = json.loads(files["modflow6_manifest.json"])
    assert manifest["validation"]["official_model_run"]
    for name in manifest["files"]:
        (tmp_path/name).write_bytes(files[name])
    sim = MFSimulation.load(sim_ws=tmp_path,verbosity_level=0)
    for model,field,donor in (
            ("gwf","initial_head",support.initial_head),
            ("gwe","initial_temperature",support.initial_temperature-273.15),
            ("gwt","initial_concentration",support.initial_concentration/1000),
            ("gwt2","initial_concentration_2",support.initial_concentration_2/1000)):
        np.testing.assert_allclose(sim.get_model(model).ic.strt.array,ds[field].fillna(donor).values,rtol=1e-7)


@pytest.mark.parametrize("fault,reason", [("time","period_origin"),("species","solute_name"),
                                          ("negative","浓度不能为负"),("unit","单位")])
def test_initial_fields_require_matching_definitions(tmp_path,fault,reason):
    ds,support = initial_fields()
    if fault=="time":
        support.attrs["period_origin"]="2020-01-02T00:00:00Z"
    if fault=="species":
        support.initial_concentration.attrs["solute_name"]="Tracer B"
    if fault=="negative":
        support.initial_concentration.values[0]=-1
    if fault=="unit":
        support.initial_temperature.attrs["units"]="m/day"
    from ecodata.core.exceptions import SchemaError
    messages = []
    with pytest.raises((ValueError,SchemaError),match=reason):
        prepare(scan_initial(tmp_path,ds,support),lambda _:None,provider=messages.append)
    assert not messages


def test_disu_faces_and_reciprocity():
    d = Domain(refined())
    g = d.geometry
    assert d.layers==2 and g["nodes"]==60
    assert g["area"]==[10000]*40+[20000]*20
    neighbors = {}
    n = 0
    for i,count in enumerate(g["iac"]):
        assert g["ja"][n]==i
        for j in range(n+1,n+count):
            neighbors[i,g["ja"][j]]=j
        n += count
    assert n==g["nja"]
    assert sum(g["ihc"][p]==0 for (i,j),p in neighbors.items() if i<j)==40
    for (i,j),p in neighbors.items():
        q = neighbors[j,i]
        assert g["hwva"][p]==g["hwva"][q]
        if g["ihc"][p]:
            assert abs(g["angldegx"][p]-g["angldegx"][q])==180
        else:
            assert g["hwva"][p]==10000


@native
def test_unchanged_tracer_and_independent_reaction():
    ds = mixture()
    changed = Domain(ds)
    neutral = Domain(ds.drop_vars(["bulk_density","distribution_coefficient_2","decay_rate_2","sorbed_decay_rate_2"]))
    fields = [results(solve(build(d),d)[1]) for d in (neutral,changed)]
    np.testing.assert_allclose(fields[0].concentration,fields[0].concentration_2,atol=1e-12)
    for key in ("head","concentration","temperature"):
        np.testing.assert_allclose(fields[0][key],fields[1][key],atol=1e-12)
    assert fields[1].concentration_2[-1].mean()<fields[0].concentration_2[-1].mean()
    assert fields[1].concentration_2.attrs["solute_name"]=="Tracer B"


@native
def test_dynamic_lake():
    d = Domain(dynamic_lake())
    report,out = solve(build(d),d)
    ds = results(out)
    lake = ds.lake_stage[:,0].values
    assert lake[2]>lake[0] and lake[-1]<lake[2]
    assert max(report["lake"]["max_abs_discrepancy_percent"].values())<=.1
    assert "prescribed_temperature" not in report["lake"]
    assert ds.lake_concentration[-1,0]>ds.lake_concentration_2[-1,0]
    assert np.ptp(ds.lake_temperature.values)>0
    assert ds["head"].shape==(6,60)


@native
@pytest.mark.parametrize("name", ["refined-fusion.zip","active-fusion.zip"])
def test_fusion_on_unequal_layers(tmp_path,name):
    from flopy.mf6 import MFSimulation
    path = EXAMPLES/name
    scan,_ = Scanner().scan(str(path),shallow=True)
    v = prepare(scan,lambda _:None)
    files = dict(execute(scan,v,lambda _:None,solve=True)["files"])
    rows = json.loads(files["modflow6_fusion.json"])["fields"]
    assert [(r["pairs_after"],r["changed_cells"]) for r in rows]==[(684,36),(342,18)]
    assert all(r["default"]=="fusion" and not r["overlap"] for r in rows)
    m = json.loads(files["modflow6_manifest.json"])
    if name=="active-fusion.zip":
        assert max(m["solver"]["lake"]["max_abs_discrepancy_percent"].values())<=.1
    else:
        assert not m["solver"]["lake"]["prescribed_temperature"]["closed_system_verified"]
    for name in m["files"]:
        (tmp_path/name).write_bytes(files[name])
    sim = MFSimulation.load(sim_ws=tmp_path,verbosity_level=0)
    with ZipFile(path) as z:
        a,b,c = [xr.load_dataset(io.BytesIO(z.read(n+".nc")),engine="scipy").hydraulic_conductivity
                 for n in ("main","support","extra")]
    np.testing.assert_allclose(sim.get_model("gwf").npf.k.array,a.fillna(b).fillna(c).values,rtol=1e-7)
    assert sim.get_model("gwt2").mst.sorption.get_data().lower()=="linear"
    assert results(files).sizes["node"]==1080


@pytest.mark.parametrize("fault,match",[
    ("names","solute_name"),("missing","sorbed_decay_rate"),("boundary","wel_concentration_2"),
    ("negative","decay_rate"),("identity","溶质名称"),("layer","node_layer"),("gap","垂向"),
    ("recharge","顶层"),("vertex","顶点"),("rain","lake_rainfall"),("steady","全瞬变"),
    ("input","lake_inflow_temperature")])
def test_invalid(fault,match):
    ds=dynamic_lake()
    if fault=="names": ds.initial_concentration_2.attrs["solute_name"]="Tracer A"
    if fault=="missing": del ds["sorbed_decay_rate_2"]
    if fault=="boundary": del ds["wel_concentration_2"]
    if fault=="negative": ds.decay_rate_2.values[1]=-1.
    if fault=="identity": ds.chd_concentration_2.attrs["solute_name"]="other"
    if fault=="layer": ds.node_layer.values[5]=2
    if fault=="gap": ds.top.values[40]=4.9
    if fault=="recharge": ds.recharge.values[:,41]=.05
    if fault=="vertex": ds.cell_vertices.values[1,1]=999
    if fault=="rain": ds.lake_rainfall.values[1]=-1.
    if fault=="steady": ds.transient.values[0]=0
    if fault=="input": del ds["lake_inflow_temperature"]
    with pytest.raises(ValueError,match=match):
        Domain(ds)
