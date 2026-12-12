"""Actual runtime composition, with a desktop pass on authorized recovery."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.platform_search import platform_registry
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop import field_workflows
from ecodata.desktop.scan import inventory


def data(edge=False, days=20):
    lat=np.linspace(30,32,6)
    lon=np.linspace(110,112,6)
    time=pd.date_range("2025-01-01",periods=days)
    values=280+np.arange(days)[:,None,None]*.2+lat[None,:,None]*.3+lon[None,None,:]*.17
    complete=values.copy()
    values[:,0 if edge else 2,2]=np.nan
    ds=xr.Dataset(dict(temperature=(("time","lat","lon"),values,dict(units="K",
                  physical_variable="air_temperature", physical_definition="synthetic air temperature",
                  temporal_semantics="instantaneous",spatial_semantics="grid_estimate",data_kind="continuous"))),
                  coords=dict(lat=lat,lon=lon,time=time),attrs=dict(crs="EPSG:4326",source_id="synthetic-thermal-model"))
    ds.time.attrs["standard_name"]="time"
    return ds,complete


def graph(allow):
    return dict(nodes=[dict(id="first",algorithm="temporal.raster_nearest",parents=["source:0"],parameters={}),
                       dict(id="last",algorithm="spatial.xarray_cubic",parents=["first"],
                            parameters={"cubic_gap_policy":"linear_interior"} if allow else {})],output="last")


def context(ds):
    return AlgorithmContext((EcoDataBundle(ds),),"temperature","continuous",
       target_lat=tuple(ds.lat.values), target_lon=tuple(ds.lon.values),
       parameters={"raster_target_times":[str(t) for t in ds.time.values]})


def test_only_authorized_interior_recovery_gets_a_bridge():
    ds,clean=data()
    p=UnifiedAlgorithmPipeline(platform_registry())
    with pytest.raises(ValueError,match="finite source cells"):
        p.run_graph(context(ds),graph(False),allow_method_replanning=False)
    result=p.run_graph(context(ds),graph(True),allow_method_replanning=False)
    ids=[step["algorithm"] for step in result.report["graph"]["nodes"]]
    assert ids==["temporal.raster_nearest","reconstruction.grid_gap_linear","spatial.xarray_cubic"]
    assert result.report["connection"]["planner"]=="APE"
    assert result.data.dataset.attrs["interior_gap_cells_estimated"]==len(ds.time)
    assert np.isfinite(result.data.dataset.temperature).all()
    np.testing.assert_allclose(result.data.dataset.temperature,clean,atol=.006)
    more=ds.copy(deep=True)
    more["temperature"].data=ds.temperature.values+1.2
    adjusted=p.run_graph(context(more),graph(True),allow_method_replanning=False)
    np.testing.assert_allclose(adjusted.data.dataset.temperature,result.data.dataset.temperature+1.2,atol=.001)
    bad,_=data(edge=True)
    with pytest.raises(ValueError,match="finite source cells"):
        p.run_graph(context(bad),graph(True),allow_method_replanning=False)


def test_desktop_binds_target_time_and_replays_the_ape_bridge(tmp_path):
    ds,_=data()
    path=tmp_path/"input.nc"
    ds.to_netcdf(path)
    scans=dict(path=tmp_path,signature=tuple(inventory(tmp_path)),rows=[dict(
        format="NetCDF",ref=(str(path),None,None,None),bytes=path.stat().st_size,fields=[dict(name="temperature",unit="K")])])
    row=dict(task="known-gap",scope={"variable":"temperature"},field_workflow=True,graph=graph(True),
             field_bindings=[dict(id="source:0",field_id="D1.F1",variable="temperature")],
             resource_bindings=dict(target_time="D1.F1",target_grid="D1.F1"))
    field_workflows.verify(scans,[row])
    assert row["field_trial_passed"],row["field_trials"]
    tested = row["field_trials"][-1]["public_executed_graph"]
    assert [item["algorithm"] for item in tested["nodes"]]==[
        "temporal.raster_nearest","reconstruction.grid_gap_linear","spatial.xarray_cubic"]
    out=field_workflows.selected_result(scans,row)
    assert out["files"]
    assert out["original_report"][0]["formal_acceptance"]["graph"]==tested
