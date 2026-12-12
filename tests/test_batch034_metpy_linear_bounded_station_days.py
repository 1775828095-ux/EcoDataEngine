"""Exact temporal support through the MetPy raster-centre adapter, no extrapolation."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr

from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from test_batch032_raster_nearest_daily_station import V, TAKE, fixture, node, run

A="raster_task.station.metpy_linear"
B="reconstruction.daily_ffill"


def stages():
    return node("a",A,"source:0"),node("site",TAKE,"a",series_kind="daily_precipitation"),node("b",B,"site")


@pytest.mark.parametrize("clock",["00:00","12:00"])
def test_true_native_raster_linear_interpolation_keeps_full_missing_day_until_B(clock):
    d,c=fixture(clock)
    a,station,b=stages()
    native=run(c,a)
    assert native[V].isel(time=2).isnull().all().item()
    assert native[V].attrs["source_role"]=="model_estimate"
    assert "within-hull linear" in native[V].attrs["spatial_support_basis"]
    np.testing.assert_array_equal(native.time_bounds,d.time_bounds)
    old=run(c,a,station,b)
    assert old[V+"__recovered"].sum().item()==1 and old[V].attrs["spatial_semantics"]=="point_estimate"
    candidates=[]
    raw=dict(station,parents=["source:0"])
    normal_raw=run(c,raw,b)[V].isel(time=2).item()
    for y,x in [(2,1),(2,2),(1,2)]:
        changed=d.copy(deep=True);changed[V].values[1,y,x]+=.6
        ctx=replace(c,sources=(EcoDataBundle(changed),))
        adjusted=run(ctx,a,station,b)[V].isel(time=2).item()
        raw_b=run(ctx,raw,b)[V].isel(time=2).item()
        candidates.append(adjusted-old[V].isel(time=2).item())
        assert raw_b==pytest.approx(normal_raw)
    assert max(candidates)>.005
    with xr.open_dataset(BytesIO(old.to_netcdf())) as back:
        np.testing.assert_allclose(back[V],old[V])
        np.testing.assert_array_equal(back.time_bounds,d.time_bounds)


@pytest.mark.parametrize(("scope","response"),[("outside","in-domain"),("cell","not partial"),("bad-clock","Time bounds"),
     ("protected","Protected evaluation"),("no-site","Explicit single labelled raster")])
def test_refuses_unverified_native_daily_metpy_support(scope,response):
    d,c=fixture("12:00")
    if scope=="outside":c=replace(c,target_lat=(34.0,34.3,34.6))
    elif scope=="cell":d[V].values[1,1,1]=np.nan
    elif scope=="bad-clock":d["time_bounds"].values[1,1]-=np.timedelta64(1,"h")
    elif scope=="protected":d.attrs["split"]="holdout"
    else:c=replace(c,parameters={})
    with pytest.raises(DAGError,match=response):
        run(c,stages()[0])
