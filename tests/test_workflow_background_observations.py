"""Real desktop residual fusion consumes the produced background and independent measured parent."""
from contextlib import ExitStack
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.platform_search import platform_registry
from ecodata.desktop import field_workflows
from ecodata.desktop.scan import inventory
from ecodata.desktop.workflow_inputs import bind_workflow_inputs, residual_observation_sources


EPOCH = "2025-04-06T05:00:00"


@pytest.fixture
def declared_temperature_range(monkeypatch):
    monkeypatch.setattr(field_workflows, "resolve_model_preprocessing",
                        lambda scan, row: {"target_valid_range": [0., 305.]})


def fixture(tmp_path, *, corner=319., shift=0., held=2000., csv=False, role="measured", epoch=EPOCH):
    tmp_path.mkdir(exist_ok=True)
    coords = dict(lat=np.linspace(31, 32, 5), lon=np.linspace(110, 111, 5), time=np.datetime64(EPOCH))
    grid = 294. + .7*np.add.outer(np.arange(5), np.arange(5))
    grid[-1, -1] = corner
    ds = xr.Dataset({"temperature": (("lat", "lon"), grid,
            dict(units="K", physical_variable="air_temperature", temporal_semantics="instantaneous",
                 spatial_semantics="grid_estimate", data_kind="continuous"))}, coords=coords,
             attrs=dict(time_basis="UTC", crs="EPSG:4326", source_id="independent_model_grid"))
    a_path = tmp_path/"model.nc"
    ds.to_netcdf(a_path)
    frame = pd.DataFrame(dict(station_id=["west", "north", "east", "south", "west"],
                              time=[epoch+"Z"]*5, latitude=[31.2, 31.72, 31.7, 31.25, 31.2],
                              longitude=[110.2, 110.28, 110.79, 110.74, 110.2],
                              variable=["air_temperature"]*5, unit=["K"]*5,
                              value=[294+shift, 297+shift, 298+shift, 296+shift, held],
                              qc_flag=["VALID"]*5, split=["train"]*4+["holdout"],
                              source_role=[role]*5))
    metadata = dict(source_role=role, time_basis="UTC", crs="EPSG:4326", temporal_semantics="instantaneous",
                    ecodata_resource_role="observations", ecodata_resource_provenance=role)
    b_path = tmp_path/("measurement.csv" if csv else "measurement.nc")
    if csv:
        # All station evidence survives in persisted data columns, not in a recommendation's role.
        frame["crs"] = "EPSG:4326"
        frame["temporal_semantics"] = "instantaneous"
        frame.to_csv(b_path,index=False)
    else:
        xr.Dataset.from_dataframe(frame.rename_axis("observation")).assign_attrs(metadata).to_netcdf(b_path)
    scan = dict(path=tmp_path, signature=tuple(inventory(tmp_path)),
                rows=[dict(name="model.nc", format="NetCDF", ref=(a_path,None,None,None),
                           bytes=a_path.stat().st_size, fields=[dict(name="temperature",unit="K")]),
                      dict(name=b_path.name, format="CSV" if csv else "NetCDF", ref=(b_path,None,None,None),
                           bytes=b_path.stat().st_size, fields=[dict(name="value",unit="K")], metadata={} if csv else metadata)])
    g = dict(nodes=[dict(id="a",algorithm="constraint.declared_range_projection",parents=["source:0"],
                         parameters={"target_valid_range":[0.,305.]}),
                    dict(id="b",algorithm="fusion.residual",parents=["a","source:1"],parameters={})],
             output="b")
    row = dict(task="two-measured-parents", scope={"variable":"temperature"}, field_workflow=True, graph=g,
               field_bindings=[dict(id="source:0",field_id="D1.F1",variable="temperature"),
                               dict(id="source:1",field_id="D2.F1",variable="value",resource_role="observations")])
    return scan,row


def product(scan, row):
    field_workflows.verify(scan,[row])
    assert row["field_trial_passed"], row["field_trials"]
    result=field_workflows.selected_result(scan,row)
    assert result["files"]
    report=result["original_report"][0]
    assert report["public_executed_graph"]["nodes"][-1]["parents"] == ["a","source:1"]
    assert "未完成独立融合精度评分" in result["local"]["reason"]
    (path,payload),=result["files"]
    with xr.open_dataset(BytesIO(payload)) as out:
        assert out.attrs["observation_count"] == 4  # the fifth, held row cannot feed B
        assert out.attrs["observation_source"] == "independent_measured_parent"
        return out.load()


def test_desktop_residual_uses_a_grid_and_independent_measurements(tmp_path, declared_temperature_range):
    x=product(*fixture(tmp_path/"base"))
    p=product(*fixture(tmp_path/"different-a", corner=292.))
    o=product(*fixture(tmp_path/"different-stations", shift=2.))
    v=product(*fixture(tmp_path/"different-holdout", held=-8000.))
    # A clipped the upstream grid before B used it; the raw value was 319.
    assert float(x.background_value[-1,-1]) == 305.
    assert float(p.background_value[-1,-1]) == 292.
    assert abs(float(x.temperature[-1,-1]-p.temperature[-1,-1])) > 10
    np.testing.assert_allclose(o.temperature-x.temperature,2.,rtol=0,atol=1e-9)
    xr.testing.assert_identical(v.temperature,x.temperature)


def test_checked_csv_station_port_runs_same_desktop_path(tmp_path, declared_temperature_range):
    out=product(*fixture(tmp_path/"csv",csv=True))
    assert out.temperature.shape==(5,5)
    assert np.isfinite(out.temperature).all()


def test_do_not_promote_simulated_or_wrong_epoch_to_measured_parent(tmp_path, declared_temperature_range):
    scan,row=fixture(tmp_path/"not-measured",role="simulated")
    field_workflows.verify(scan,[row])
    assert not row["field_trial_passed"]
    assert "provenance" in row["field_trials"][0]["failure"]["reason"]
    scan,row=fixture(tmp_path/"wrong-epoch",epoch="2025-04-06T06:00:00")
    field_workflows.verify(scan,[row])
    assert not row["field_trial_passed"]
    assert "every actual upstream grid instant" in row["field_trials"][0]["failure"]["reason"]


def test_reject_station_input_as_held_or_background(tmp_path):
    scan,row=fixture(tmp_path/"held")
    registry=platform_registry()
    with ExitStack() as stack, pytest.raises(ValueError,match="independent acceptance"):
        bind_workflow_inputs(scan,row["field_bindings"],row["graph"],stack,registry=registry,
                             variable="temperature",sample_phase="acceptance")
    row["graph"]["nodes"][0]["parents"]=["source:1"]
    with pytest.raises(ValueError,match="generic numerical or background"):
        residual_observation_sources(row["graph"])


@pytest.mark.parametrize("automatic", [False, True])
def test_actual_scanner_and_public_graph_admit_the_measured_station_input(tmp_path, automatic, declared_temperature_range):
    from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
    from ecodata.desktop.scan import Scanner

    _, sample = fixture(tmp_path/"scanner")
    scan, _ = Scanner().scan(tmp_path/"scanner")
    def field_id(name, variable):
        for i, row in enumerate(scan["rows"],1):
            if row["name"] == name:
                return next(f"D{i}.F{j}" for j, field in enumerate(row["fields"],1) if field["name"] == variable)
        raise AssertionError(name)
    a,b = field_id("model.nc","temperature"), field_id("measurement.nc","value")
    protocol = make_field_workflow_protocol(scan, {"fields": [a,b]}, {}, {})
    assert protocol["binding_status"] == "bound"
    assert protocol["sources"][1]["allowed_numerical_observation_ports"] == {"fusion.residual":"second_parent"}
    public = sample["graph"]
    public["nodes"][0]["parents"] = [a]
    public["nodes"][1]["parents"] = ["a"] if automatic else ["a",b]
    row = field_workflow_option(dict(graph=public), dict(id="scanned",field_workflow_protocol=protocol))
    if automatic:
        assert row["automatic_connections"] == [dict(node="b",role="measured_station_parent",field=b)]
    out=product(scan,row)
    assert np.isfinite(out.temperature).all()


@pytest.mark.parametrize("fault, expected", [
    ("bad_crs", "CRS differs"),
    ("wrong_unit", "identical units"),
    ("date_only", "reporting dates or numeric offsets"),
])
def test_bad_geometry_unit_and_calendar_values_are_blocked(tmp_path, fault, expected, declared_temperature_range):
    scan,row=fixture(tmp_path/fault)
    path=scan["rows"][1]["ref"][0]
    with xr.open_dataset(path) as raw:
        station=raw.load()
    if fault=="bad_crs":
        station.attrs["crs"]="EPSG:4269"
        scan["rows"][1]["metadata"]["crs"]="EPSG:4269"
    elif fault=="wrong_unit":
        station["unit"]=(station["unit"].dims,["degC"]*5)
    else:
        station["time"]=(station["time"].dims,["2025-04-06"]*5)
    station.to_netcdf(path)
    scan["rows"][1]["bytes"]=path.stat().st_size
    scan["signature"]=tuple(inventory(path.parent))
    field_workflows.verify(scan,[row])
    assert not row["field_trial_passed"]
    assert expected in row["field_trials"][0]["failure"]["reason"]


def test_independent_station_inputs_are_matched_per_upstream_epoch():
    from ecodata.algorithms.contracts import AlgorithmContext
    from ecodata.algorithms.workflow_station_ports import checked_observation_parent
    from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
    from ecodata.core.schemas import EcoDataBundle

    times=pd.date_range(EPOCH,periods=2,freq="h")
    ary=np.stack([293.+np.add.outer(np.arange(3),np.arange(3)),294.+np.add.outer(np.arange(3),np.arange(3))])
    field=xr.Dataset({"t": (("time","lat","lon"), ary, dict(units="K",physical_variable="air_temperature",
                            temporal_semantics="instantaneous",spatial_semantics="grid_estimate"))},
                     coords=dict(time=times,lat=[31.,31.5,32.],lon=[110.,110.5,111.]),
                     attrs=dict(crs="EPSG:4326",time_basis="UTC"))
    raw=pd.DataFrame(dict(time=np.repeat(times,4),station_id=list("abcd")*2, latitude=[31.1,31.1,31.9,31.9]*2,
                          longitude=[110.1,110.9,110.1,110.9]*2,variable=["air_temperature"]*8,unit=["K"]*8,
                          value=[295.,296.,297.,298.,301.,302.,303.,304.],qc_flag=["VALID"]*8,split=["train"]*8))
    dataset=xr.Dataset.from_dataframe(raw).assign_attrs(crs="EPSG:4326",time_basis="UTC",
                            source_role="measured",temporal_semantics="instantaneous")
    measured=checked_observation_parent(dataset,field_metadata={})
    graph=dict(nodes=[dict(id="b",algorithm="fusion.residual",parents=["source:0","source:1"],parameters={})],output="b")
    context=AlgorithmContext((EcoDataBundle(field),EcoDataBundle(measured)),"t","continuous")
    result=UnifiedAlgorithmPipeline(platform_registry()).run_graph(context,graph)
    np.testing.assert_allclose(result.data.dataset.t[1]-result.data.dataset.t[0],6.0,atol=1e-9)
    assert result.data.dataset.attrs["observation_epochs"]==2
