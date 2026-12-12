"""Spatial model-cell estimates on real UTC days before independent site gap repair."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_batch032_raster_nearest_daily_station import V, TAKE, fixture, node, run


@pytest.mark.parametrize(("A","B","label","day"),[
    ("raster_task.fusion.idw","reconstruction.daily_ffill","inverse-distance interpolation","12:00"),
    ("raster_task.pchip","reconstruction.daily_linear","shape-preserving PCHIP","00:00"),
])
def test_only_actual_in_domain_model_centres_and_native_day_values_feed_the_repair(A,B,label,day):
    d,c=fixture(day)
    a=node("a",A,"source:0")
    x=node("site",TAKE,"a",series_kind="daily_precipitation")
    b=node("b",B,"site")
    grid=run(c,a)
    assert label in grid[V].attrs["spatial_support_basis"]
    assert grid[V].isel(time=2).isnull().all().item()
    assert grid[V].attrs["spatial_semantics"]=="grid_estimate" and grid[V].attrs["source_role"]=="model_estimate"
    np.testing.assert_array_equal(grid.time_bounds,d.time_bounds)
    output=run(c,a,x,b)
    assert output[V+"__recovered"].sum().item()==1
    assert output[V].attrs["spatial_semantics"]=="point_estimate"
    change=d.copy(deep=True);change[V].values[1,2,1]+=.7
    v=replace(c,sources=(EcoDataBundle(change),))
    dn=run(v,a,x,b)
    assert abs(dn[V].isel(time=2).item()-output[V].isel(time=2).item())>.01
    bypass=dict(x,parents=["source:0"])
    np.testing.assert_allclose(run(v,bypass,b)[V],run(c,bypass,b)[V])
    with xr.open_dataset(BytesIO(output.to_netcdf())) as reread:
        np.testing.assert_array_equal(reread.time_bounds,d.time_bounds)
        np.testing.assert_allclose(reread[V],output[V])
    subset=d.copy(deep=True);subset[V].values[1,1,1]=np.nan
    with pytest.raises(DAGError,match="not partial"):
        run(replace(c,sources=(EcoDataBundle(subset),)),a,x,b)


@pytest.mark.parametrize("A",["raster_task.fusion.idw","raster_task.pchip"])
def test_daily_model_only_scope_refuses_moved_hull_or_protected_input(A):
    d,c=fixture("12:00");a=node("a",A,"source:0")
    outside=replace(c,target_lat=(34.,34.3,34.55))
    with pytest.raises(DAGError,match="in-domain"):
        run(outside,a)
    d.attrs["split"]="holdout"
    with pytest.raises(DAGError,match="Protected evaluation"):
        run(c,a)
