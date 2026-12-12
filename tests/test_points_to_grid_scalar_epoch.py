"""Spatial proof: a real modeled point snapshot keeps its source epoch, not the template's."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.contracts import AlgorithmContext
from ecodata.algorithms.pipeline import UnifiedAlgorithmPipeline
from ecodata.algorithms.platform_search import platform_registry
from ecodata.core.schemas import EcoDataBundle

STAMP=np.datetime64("2024-03-21T09:00:00","ns")
A="bridge.points_to_grid"
B="raster_task.pchip"


@pytest.mark.parametrize("time_mode",["instant","interval","missing","invalid_bounds"])
def test_spatial_point_raster_keeps_only_real_point_clock(time_mode):
    loc=np.asarray([(30.,110.),(30.05,111.),(31.,110.05),(31.02,111.),
                    (30.42,110.7),(30.66,110.37)])
    attrs=dict(units="K",data_kind="continuous",spatial_semantics="point_estimate",
               temporal_semantics="interval_mean" if time_mode=="interval" else "instantaneous")
    point=xr.Dataset({"v":("point",280.+2*(loc[:,0]-30)+3*(loc[:,1]-110),attrs)},
                     coords=dict(lat=("point",loc[:,0]),lon=("point",loc[:,1])),
                     attrs=dict(crs="EPSG:4326",source_role="model_estimate"))
    if time_mode!="missing":
        point=point.assign_coords(time=xr.DataArray(STAMP,attrs={"timezone":"UTC"}))
    if time_mode in {"interval","invalid_bounds"}:
        bounds=np.array([STAMP,STAMP+np.timedelta64(1,"h")])
        if time_mode=="invalid_bounds":bounds-=np.timedelta64(2,"h")
        point["actual_bounds"]=("vertices",bounds)
        point.time.attrs["bounds"]="actual_bounds"
        point.time.encoding["units"]=point.actual_bounds.encoding["units"]="hours since 2024-03-21"
    geometry=xr.Dataset(coords=dict(lat=[30.15,30.4,30.65,30.9],lon=[110.17,110.4,110.62,110.84],
                   time=xr.DataArray(STAMP+np.timedelta64(2,"h"),attrs={"timezone":"UTC"})),
                   attrs=dict(crs="EPSG:4326"))
    y=(30.20,30.50,30.79);x=(110.20,110.51,110.72)
    case=AlgorithmContext((EcoDataBundle(point),EcoDataBundle(geometry)),"v","continuous",y,x,model_constraints={"unit":"K"})
    graph=dict(nodes=[dict(id="place",algorithm=A,parents=["source:0","source:1"],parameters={"method":"linear"}),
                      dict(id="smooth",algorithm=B,parents=["place"],parameters={})],output="smooth")
    p=UnifiedAlgorithmPipeline(platform_registry()).compose(case,graph,auto_bridge=False)
    out=p.data.dataset
    np.testing.assert_allclose(out.v,280+2*(np.array(y)[:,None]-30)+3*(np.array(x)[None,:]-110),atol=1e-9)
    assert out.v.attrs["spatial_semantics"]=="grid_estimate" and out.attrs["source_role"]=="model_estimate"
    if time_mode=="missing":
        assert "time" not in out.coords
    else:
        assert out.time.ndim==0 and out.time.values==STAMP and out.time.attrs["timezone"]=="UTC"
    if time_mode=="interval":
        np.testing.assert_array_equal(out.actual_bounds,point.actual_bounds)
        assert out.time.attrs["bounds"]=="actual_bounds"
    else:
        assert "actual_bounds" not in out
        if "time" in out.coords: assert "bounds" not in out.time.attrs
    with xr.open_dataset(BytesIO(out.to_netcdf())) as parsed:
        xr.testing.assert_equal(out,parsed)
