"""Only actual disclosed native model rain can be projected before onsite daily interpolation."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.field_workflows import execute,verify
from ecodata.desktop.recommendations import field_workflow_option,make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from ecodata.desktop.workflow_alternatives import include_training_resources
from ecodata.desktop.workflow_inputs import _verified_native_rain_projection
from test_batch035_native_daily_station_successors import V,model,node

A="raster_task.nonnegative"
B="reconstruction.daily_linear"


def scansim(path,ds,c,*,frozen=None):
    path.mkdir()
    target=c.parameters["verified_station_target"]
    survey=xr.Dataset({V:(("lat","lon"),[[np.nan]],dict(units="mm/day",spatial_semantics="point",source_role="measured"))},
        coords=dict(lat=[target["lat"]],lon=[target["lon"]]),attrs=dict(crs="EPSG:4326",station_id=target["entity_id"],
       source_id=target["source_id"],source_role="measured",ecodata_resource_role="station_series_target",
       ecodata_resource_variable=V,ecodata_resource_for=ds.attrs["source_id"],ecodata_resource_provenance="measured"))
    ds.to_netcdf(path/"model.nc");survey.to_netcdf(path/"geometry.nc")
    scan,_=Scanner().scan(path);fields={};src=None
    for i,row in enumerate(scan["rows"],1):
        j,f=next((j,f) for j,f in enumerate(row["fields"],1) if f["name"]==V)
        k=f"D{i}.F{j}"; fields[k]=dict(variable_name=V,header=f.get("original_header",V))
        if row["name"]=="model.nc":src=k
    p=make_field_workflow_protocol(scan,{"fields":[src]},{},fields)
    include_training_resources(scan,p,fields)
    graph=dict(nodes=[node("guard",A,src),node("daily",B,"guard")],output="daily")
    option=field_workflow_option(dict(graph=graph),dict(id="bounded-original-rain-project-and-repair",field_workflow_protocol=p))
    if frozen is None:
        verify(scan,[option])
        assert option["field_trial_passed"],option["field_trials"]
        frozen=next(t["public_executed_graph"] for t in option["field_trials"] if t["phase"]=="development" and t["status"]=="PASS")
    f,_,r=execute(scan,option,full=True,frozen_graph=frozen)
    assert r["public_executed_graph"]==frozen
    assert [n["algorithm"] for n in frozen["nodes"]]==[A,"bridge.station_series",B]
    with xr.open_dataset(BytesIO(f[1])) as ds:return ds.load(),frozen


def test_actual_scanned_original_rain_and_independent_geometry_support_desktop_auto(tmp_path):
    d,c=model(grid=True)
    d[V].values[6,0,0]=-.5
    a,frozen=scansim(tmp_path/"original",d,c)
    new=d.copy(deep=True);new[V].values[6,0,0]=.7
    b,_=scansim(tmp_path/"changed-model-only",new,c,frozen=frozen)
    assert a[V+"__recovered"].sum().item()==1
    assert (b[V]-a[V]).isel(time=7).item()==pytest.approx(.35)
    np.testing.assert_array_equal(a.time_bounds,d.time_bounds)
    assert a[V].attrs["source_role"]=="model_estimate"


def test_measured_unverified_or_unrelated_scanned_projection_is_never_authorized(tmp_path):
    d,c=model(grid=True);d[V].values[6,0,0]=-.5
    graph=dict(nodes=[node("a",A,"source:0"),node("b",B,"a")],output="b")
    r=platform_registry()
    unsafe=d.assign_attrs(source_role="measured")
    with pytest.raises(ValueError,match="model provenance"):
        _verified_native_rain_projection(replace(c,sources=(EcoDataBundle(unsafe),)),graph,r)
    no_identity=replace(c,parameters={})
    assert not _verified_native_rain_projection(no_identity,graph,r).model_constraints.get("nonnegative")
    unrelated=dict(nodes=[graph["nodes"][0],node("b","reconstruction.daily_nearest","a")],output="b")
    assert not _verified_native_rain_projection(c,unrelated,r).model_constraints.get("nonnegative")
