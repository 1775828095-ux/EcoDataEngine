"""A's actual regular hourly means can donate strictly inside the same UTC native frame."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import xarray as xr
from ecodata.algorithms.dag import DAGError
from ecodata.core.schemas import EcoDataBundle
from ecodata.desktop.pair_processing import artifact
from test_raster_pchip_scoped_interval import VAR, ctx, hour, pipe


def source():
    ds=hour(8)
    for axis in ("lat","lon"):
        x=ds[axis].values
        ds[axis+"_bounds"]=((axis,"edges"),x[:,None]+(x[1]-x[0])*np.array([-.5,.5]))
        ds[axis].attrs["bounds"]=axis+"_bounds"
    ds.attrs.update(source_id="true-original-native-temperature",source_role="simulation")
    ds[VAR].attrs["spatial_semantics"]="cell_mean"
    ds[VAR].values[2:4,2,2]=np.nan
    return ds


def run(ds,*steps,scope=None):
    if scope is None:
        scope=replace(ctx(ds),target_lat=None,target_lon=None)
    p=pipe()
    return p.run_graph(scope,dict(nodes=list(steps),output=steps[-1]["id"]),auto_bridge=False,
                       allow_method_replanning=False)

A=dict(id="A",algorithm="temporal.semantic",parents=["source:0"],parameters={"target_time_frequency":"2h"})
B=dict(id="B",algorithm="reconstruction.grid_gap_cubic",parents=["A"],
       parameters={"grid_gap_recovery":True,"grid_gap_interior_only":True})

def test_actual_hourly_semantic_aggregation_donates_to_a_distinct_spatial_hole_and_preserves_bounds():
    d=source()
    x=run(d,A).data.dataset
    y=run(d,A,B).data.dataset
    actual=x[VAR].values
    miss=np.isnan(actual)
    np.testing.assert_array_equal(np.argwhere(miss),[[1,2,2]])
    np.testing.assert_array_equal(y[VAR].values[~miss],actual[~miss])
    np.testing.assert_array_equal(y.grid_gap_recovered,miss)
    np.testing.assert_array_equal(y.time_bounds,x.time_bounds)
    np.testing.assert_array_equal(y.time,x.time)
    altered=d.copy(deep=True)
    for i,j in ((1,2),(2,1),(2,3),(3,2)):
        altered[VAR].values[2:4,i,j]+=1.6
    extra=run(altered,A,B).data.dataset
    assert float((extra[VAR]-y[VAR]).values[1,2,2])>.54
    assert y[VAR].attrs["areal_support_status"]=="unverified_centre_estimate"
    assert y[VAR].attrs["source_role"]=="model_estimate"
    with xr.open_dataset(BytesIO(artifact(y,"actual-two-hour-temperature-cubic.nc",VAR)[0][1])) as r:
        np.testing.assert_array_equal(r[VAR],y[VAR])
        np.testing.assert_array_equal(r.grid_gap_recovered,y.grid_gap_recovered)
        np.testing.assert_array_equal(r.time_bounds,x.time_bounds)
        np.testing.assert_array_equal(r.lat_bounds,d.lat_bounds)

@pytest.mark.parametrize("kind",["outside","missing_footprint","disaggregate","untrusted_file","unknown_source"])
def test_never_expand_or_convert_to_false_physical_support(kind):
    d=source()
    if kind=="outside":
        d[VAR].values[2,0,0]=np.nan
    if kind=="missing_footprint":
        d=d.drop_vars("lat_bounds")
        d.lat.attrs.pop("bounds")
    if kind=="unknown_source":
        d.attrs["source_role"]="measured"
    a=A
    if kind=="disaggregate":
        a=dict(A,parameters={"target_time_frequency":"30min"})
    if kind=="untrusted_file":
        d=run(d,A).data.dataset
        with pytest.raises(DAGError,match="Bounded cubic"):
            run(d,dict(B,parents=["source:0"]))
        return
    with pytest.raises(DAGError,match="Bounded cubic"):
        run(d,a,B)
