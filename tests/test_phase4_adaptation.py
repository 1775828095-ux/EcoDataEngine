from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.platform_search import SearchInput, make_context, parse_inputs, platform_registry
from ecodata.algorithms.registered_graph import execute_field_graph
from ecodata.algorithms.task_resources import resolve_context_resources
from ecodata.algorithms.uploaded_resources import bind_trial_inputs
from ecodata.core.schemas import EcoDataBundle
from test_resource_preparation import series, single, temporal_request


def test_exact_time_and_unit_adaptation_runs_on_actual_relation():
    time = pd.date_range("2024-05-01", periods=4, freq="D")
    attrs = dict(units="K", physical_variable="air_temperature", temporal_semantics="instantaneous",
                 spatial_semantics="grid_estimate", data_kind="continuous")
    base = xr.Dataset({"t":(("time","lat","lon"),np.full((4,2,2),281.5),attrs)},
                      coords={"time":time,"lat":[30.,31.],"lon":[110.,111.]},
                      attrs={"crs":"EPSG:4326","time_basis":"UTC"})
    other = base.assign(t=(base.t-273.15).assign_attrs(**{**attrs,"units":"degC"}))
    core = base.isel(time=slice(1,3))
    context = AlgorithmContext((EcoDataBundle(core),EcoDataBundle(other)),"t","continuous",
                               model_constraints={"unit":"K"})
    graph = dict(nodes=[dict(id="fused",algorithm="fusion.primary_weighted_mean",
                              parents=["source:0","source:1"],parameters={"primary_index":0,"primary_share":.75})],
                 output="fused")
    output, trace = execute_field_graph(graph,platform_registry(),context,auto_bridge=True)
    np.testing.assert_array_equal(output.time,core.time)
    np.testing.assert_allclose(output.t,core.t)
    assert other.sizes["time"] == 4 and other.t.attrs["units"] == "degC"
    assert {"bridge.select_time","units.harmonize"} <= {row["operation"] for row in trace}
    assert trace[-1]["adaptation"]["selected_path"]


def test_time_adapter_will_not_invent_absent_label_or_change_bounds():
    times = pd.date_range("2024-01-01",periods=3)
    source = series(times,[2,9,3])
    source["time_bounds"] = (("time","bounds"), np.column_stack((times.values,times.values+np.timedelta64(1,"D"))))
    ctx = AlgorithmContext((EcoDataBundle(source),),"v","continuous")
    graph = single("bridge.select_time")
    graph["nodes"][0]["parameters"] = {"timestamps":["2024-01-02"]}
    output,_ = execute_field_graph(graph,platform_registry(),ctx)
    xr.testing.assert_equal(output.time_bounds,source.time_bounds.isel(time=[1]))
    graph["nodes"][0]["parameters"]["timestamps"] = ["2024-01-04"]
    with pytest.raises(ValueError,match="missing target labels"):
        execute_field_graph(graph,platform_registry(),ctx)


def tagged_history():
    dates = pd.date_range("2020-01-01","2020-12-31")
    return series(dates,dates.month.to_numpy()).assign_attrs(
        split="train",ecodata_resource_role="training_reference",ecodata_resource_for="model-A",
        ecodata_resource_variable="v",ecodata_resource_provenance="measured")


def test_catalogue_identity_and_permissions_before_deriving_state(tmp_path):
    history = tagged_history()
    history.to_netcdf(tmp_path/"retained.nc")
    history.assign_attrs(ecodata_resource_for="other").to_netcdf(tmp_path/"wrong-entity.nc")
    history.assign_attrs(split="test").to_netcdf(tmp_path/"holdout.nc")
    history.assign_attrs(ecodata_resource_provenance="derived").to_netcdf(tmp_path/"derived-estimate.nc")
    current=series(pd.date_range("2021-02-01",periods=3),[7,np.nan,9])
    inputs=[SearchInput("current.nc","primary",current.to_netcdf())]
    request={**temporal_request("mm/day"),"resource_catalog_directory":str(tmp_path)}
    attached=bind_trial_inputs(inputs,request)
    assert len(attached)==2 and attached[1].filename=="retained.nc"
    assert attached[1].metadata["resource_catalogue"]["method"]=="local_catalogue"
    assert len(bind_trial_inputs(inputs,{**request,"allow_training":False}))==1
    context,_,_=make_context(parse_inputs(attached)[0],request)
    output,trace=execute_field_graph(single("reconstruction.daily_month_mean"),platform_registry(),context)
    np.testing.assert_array_equal(output.v.values.ravel(),[7,2,9])
    assert trace[-1]["outputs"]["field"]["metadata"]["task_resources"]["fitted_state"]["status"]=="DERIVED"
    history.to_netcdf(tmp_path/"duplicate.nc")
    assert len(bind_trial_inputs(inputs,request))==1


def test_local_runtime_can_derive_state_from_already_bound_history():
    current=series(pd.date_range("2021-02-01",periods=3),[7,np.nan,9])
    ctx=AlgorithmContext((EcoDataBundle(current),),"v","continuous",parameters={
        "allow_training":True,"prior_resources":{"training_reference":tagged_history()}})
    output,trace=execute_field_graph(single("reconstruction.daily_month_mean"),platform_registry(),ctx)
    assert output.v.values.ravel()[1]==2.
    assert any(node["operation"]=="resource.state" for node in trace)
    assert "fitted_state" not in ctx.parameters


def test_only_tagged_covariate_recovered_from_parent():
    ds=xr.Dataset({"target":(("lat","lon"),np.full((2,2),2.)),
                   "cov":(("lat","lon"),np.full((2,2),3.),
                          dict(feature_role="covariate",units="m",temporal_semantics="static")),
                   "truth":(("lat","lon"),np.full((2,2),4.),dict(split="test"))},
                  coords={"lat":[0.,1.],"lon":[0.,1.]},attrs={"crs":"EPSG:4326","source_id":"observed"})
    context=AlgorithmContext((EcoDataBundle(ds),),"target","continuous")
    prepared=resolve_context_resources(context,{"auxiliaries"})
    assert list(prepared.auxiliaries[0].data_vars)==["cov"]
    assert prepared.parameters["resource_preparation"]["auxiliaries"]["status"]=="BOUND_FROM_PARENT"
    assert not context.auxiliaries


def test_catalogue_target_uses_actual_declared_coordinates(tmp_path):
    current=series(pd.date_range("2021-02-01",periods=3),[7,8,9])
    geometry=xr.Dataset(coords={"lat":[31.5,32.5],"lon":[109.5,110.5]},attrs={
        "crs":"EPSG:4326","ecodata_resource_role":"target","ecodata_resource_for":"model-A",
        "ecodata_resource_variable":"v","ecodata_resource_provenance":"declared_geometry"})
    geometry.to_netcdf(tmp_path/"target.nc")
    request={**temporal_request("mm/day"),"resource_catalog_directory":str(tmp_path)}
    inputs=bind_trial_inputs([SearchInput("current.nc","primary",current.to_netcdf())],request)
    context,_,_=make_context(parse_inputs(inputs)[0],request)
    assert context.target_lat==(31.5,32.5) and context.target_lon==(109.5,110.5)
    assert context.parameters["target_grid"].attrs["crs"]=="EPSG:4326"
