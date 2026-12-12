"""Actual Barnes and universal Kriging corrections from separate same-epoch station cohorts."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.field_workflows import selected_result, verify
from ecodata.desktop.recommendations import field_workflow_option, make_field_workflow_protocol
from ecodata.desktop.scan import Scanner
from ecodata.io.structures import table_dataset


@pytest.mark.parametrize(("algorithm","param"),[
    ("station.metpy_barnes",{"minimum_neighbors":3,"search_radius":65000.}),
    ("station.pykrige_universal",{"variogram_model":"linear"}),
])
@pytest.mark.parametrize("overlap",[None,"id","position"])
def test_actual_station_interpolation_then_affine_uses_disjoint_coincident_measured_cohorts(tmp_path,algorithm,param,overlap):
    name="temperature"; model_id="model-geometry"
    time=np.datetime64("2024-05-21T11:00","ns")
    axis_y=np.linspace(31.1,31.28,6);axis_x=np.linspace(113.1,113.28,6)
    bg=xr.Dataset({name:(("lat","lon"),np.full((6,6),275.),dict(units="K",physical_variable="air_temperature",
        temporal_semantics="instantaneous",spatial_semantics="grid_estimate",data_kind="continuous"))},
        coords=dict(lat=axis_y,lon=axis_x,time=xr.DataArray(time,attrs={"time_basis":"UTC"})),
        attrs=dict(crs="EPSG:4326",time_basis="UTC",source_role="simulation",source_id=model_id))
    def table(y,x,values,group):
        return pd.DataFrame(dict(station_id=[group+str(i) for i in range(len(y))],
            time=[pd.Timestamp(time).isoformat()+"Z"]*len(y),latitude=y,longitude=x,value=values,
            variable=["air_temperature"]*len(y),unit=["K"]*len(y),qc_flag=["VALID"]*len(y),
            split=["train"]*len(y),source_role=["measured"]*len(y)))
    ay=[31.03,31.05,31.06,31.17,31.32,31.35,31.34,31.34]
    ax=[113.04,113.21,113.35,113.18,113.07,113.19,113.32,113.37]
    atable=table(ay,ax,282.+np.array([.14,.5,.7,.68,.73,.95,1.14,1.05]),"source-fit-")
    train=atable.copy()
    train["time"]=pd.to_datetime(train.time,utc=True)
    train.attrs.update(time_basis="UTC",temporal_semantics="instantaneous")
    ctx=AlgorithmContext((EcoDataBundle(bg),),name,"continuous",target_lat=tuple(axis_y),target_lon=tuple(axis_x),
        observations=train,parameters=dict(param,observation_crs="EPSG:4326",observation_time_basis="UTC"))
    actual_a=platform_registry().get(algorithm).run(ctx).data.dataset
    cal=table([31.12,31.15,31.21,31.26],[113.16,113.21,113.2,113.25],np.zeros(4),"cal-fit-")
    sampled=actual_a[name].interp(lat=xr.DataArray(cal.latitude,dims="obs"),
                                  lon=xr.DataArray(cal.longitude,dims="obs"))
    cal["value"]=1.2*sampled.values+.7
    if overlap=="id":
        cal.loc[0,"station_id"]=atable.loc[3,"station_id"]
    elif overlap=="position":
        cal.loc[0,["latitude","longitude"]]=atable.loc[3,["latitude","longitude"]].values
    for role, frame, member in [("observations",atable,"b-raw-A.nc"),("calibration_observations",cal,"c-raw-B.nc")]:
        table_dataset(frame,crs="EPSG:4326").assign_attrs(crs="EPSG:4326",source_role="measured",time_basis="UTC",
             temporal_semantics="instantaneous",ecodata_resource_role=role,ecodata_resource_for=model_id,
             ecodata_resource_variable=name,ecodata_resource_provenance="measured").to_netcdf(tmp_path/member)
    bg.to_netcdf(tmp_path/"a-geometry.nc")
    xr.Dataset({"geometry":(("lat","lon"),np.zeros((6,6)))},coords=dict(lat=axis_y,lon=axis_x),
               attrs=dict(crs="EPSG:4326")).to_netcdf(tmp_path/"d-checked-target.nc")
    scan,_=Scanner().scan(tmp_path)
    fields={r["name"]:next(f"D{i}.F{j}" for j,f in enumerate(r["fields"],1) if f["name"] in {name,"geometry","value"})
            for i,r in enumerate(scan["rows"],1)}
    proto=make_field_workflow_protocol(scan,{"fields":list(fields.values())},{},{})
    graph=dict(nodes=[dict(id="interp",algorithm=algorithm,parents=[fields["a-geometry.nc"]],parameters=param),
                      dict(id="fit",algorithm="bias.station_affine",parents=["interp"],parameters={})],output="fit")
    row=field_workflow_option(dict(graph=graph,variable=name,resource_bindings={"target_grid":fields["d-checked-target.nc"]}),
                              dict(id="actual-stations-are-disjoint",field_workflow_protocol=proto))
    verify(scan,[row])
    if overlap:
        assert not row["field_trial_passed"]
        assert "overlap" in row["field_trials"][-1]["failure"]["reason"].casefold()
        return
    assert row["field_trial_passed"],row["field_trials"]
    result=selected_result(scan,row)
    (_,payload),=result["files"]
    report,=result["original_report"]
    assert report["output_read_back"] and "formal_acceptance" not in report
    with xr.open_dataset(BytesIO(payload)) as ds:
        np.testing.assert_allclose(ds[name].values,1.2*actual_a[name].values+.7,rtol=0,atol=1e-8)
        assert ds.time.values==time and ds[name].attrs["spatial_semantics"]=="point_estimate"
    proof=next(t["outputs"]["field"]["metadata"]["report"] for t in report["trace"] if t["operation"]=="bias.station_affine")
    assert proof["scoped_calibration_observations"] and proof["training_count"]==4 and not proof["reference_used"]
